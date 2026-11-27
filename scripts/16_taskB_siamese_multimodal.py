#!/usr/bin/env python3
"""
MODEL 2 / TASK B — cross-vehicle pairing from GPS + satellite imagery.

Question: at this moment, is candidate vehicle B the TRUE transfer partner of
anchor vehicle A, or just another vehicle that happens to be nearby?

  Ground truth is REAL. Positives come from the archive's decoded vehicle-ID
  linkage (partner_receiving_from / partner_giving_to) -- the recorded fact
  that these two specific machines exchanged grain. Negatives are a different
  vehicle of the same type, active on the same day, that is NOT the anchor's
  partner. No distance threshold or speed rule is used to define any label,
  so unlike the harvest indicator this task has nothing circular in it.
  Proximity is used as an INPUT (legitimate evidence), never as the target.

ARCHITECTURE — two-tower siamese
  Each vehicle is encoded by the SAME weights:
      [ 32 GPS window features || 512-d image embedding || has_image ] -> h
  then the pair is scored jointly:
      [ h_a || h_b || haversine_distance ] -> MLP -> 1 logit
  Sharing the tower is what makes it a pairing model rather than two separate
  classifiers: the representation has to be symmetric in what it encodes about
  "a vehicle in a transfer posture".

  Distance is the real haversine metres between the two vehicles' mean window
  positions, recomputed from raw GPS. (An earlier version of this task used
  each row's own nearest-neighbour distance as a stand-in because lat/lon are
  absent from activity_features.csv; this script derives the true pair
  distance instead.)

IMAGE COVERAGE WARNING
  Imagery is heavily skewed toward combines: ~9,162 combine frames vs 1,330
  grain-cart and 671 truck frames, and 98.6% of all frames are in-field. A
  pair needs BOTH vehicles imaged, so the fully-imaged subset is small -- the
  script prints that intersection. If it is thin, report --image_mode none vs
  frozen as the ablation and be explicit that imagery covers only part of the
  pairs rather than quietly training on zero-filled embeddings.

Splits: GroupKFold on the ANCHOR vehicle_id, so no anchor vehicle appears in
both train and test. (A vehicle may still appear as a candidate in another
fold; note that in the paper.)

Usage (server):
  python scripts/16_taskB_siamese_multimodal.py --image_mode frozen
  python scripts/16_taskB_siamese_multimodal.py --image_mode none
  python scripts/16_taskB_siamese_multimodal.py --image_mode finetune --epochs 30
  python scripts/16_taskB_siamese_multimodal.py --require_both_images

Output:
  outputs/metrics/taskB_siamese_<image_mode>.json
"""
import sys, json, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             accuracy_score, precision_score, recall_score)

from src.utils.gpu_utils import get_device, set_seeds

FEATS_CSV = "data/processed/activity_features.csv"
RAW_PKL = "data/processed/df_full.pkl"
# Portable export of the raw columns needed here. A pickle written under
# numpy 2.x cannot be unpickled under numpy 1.x ("No module named
# 'numpy._core'"), so prefer the version-neutral gzip CSV when present.
RAW_COMPACT = "data/processed/df_compact.csv.gz"
IMG_FEATS = "data/processed/img_features.npy"
IMG_MANIFEST = "data/images/labels.csv"
IMG_DIR = Path("data/images")

DROP_ALWAYS = ["file_idx", "vehicle_id", "vehicle_type", "t_start_ms", "t_end_ms",
               "activity_label", "activity_name", "gt_ratio", "is_gt_window",
               "partner_receiving_from", "partner_giving_to"]

EARTH_R = 6_371_000.0


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return EARTH_R * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# ═══════════════════════════════════════════════════════════════════════════
# Data
# ═══════════════════════════════════════════════════════════════════════════

def load_base():
    """Window table + per-window mean position + image embeddings."""
    f = pd.read_csv(FEATS_CSV).reset_index(drop=True)

    raw = (pd.read_csv(RAW_COMPACT) if Path(RAW_COMPACT).exists()
           else pd.read_pickle(RAW_PKL))
    raw["_b"] = (raw.gps_time_ms // 30_000).astype("int64")
    pos = (raw.groupby(["file_idx", "_b"])[["lat", "lon"]]
              .mean().reset_index())
    f["_b"] = (f.t_start_ms // 30_000).astype("int64")
    f = f.merge(pos, on=["file_idx", "_b"], how="left")

    man = pd.read_csv(IMG_MANIFEST).reset_index().rename(columns={"index": "_row"})
    emb = np.load(IMG_FEATS)
    key = f[["file_idx", "t_start_ms"]].merge(
        man[["file_idx", "t_start_ms", "_row", "filename"]],
        on=["file_idx", "t_start_ms"], how="left")
    has = key._row.notna().values
    img = np.zeros((len(f), emb.shape[1]), dtype=np.float32)
    img[has] = emb[key._row[has].astype(int).values]

    f["_img"] = np.arange(len(f))
    f["_hasimg"] = has.astype(np.float32)
    f["_fname"] = key.filename.fillna("").values
    return f, img


def build_pairs(f, seed=42):
    """Positives from decoded vehicle-ID links; negatives from same-type,
    same-day vehicles that are not the recorded partner."""
    rng = np.random.RandomState(seed)
    f = f.copy()
    f["date"] = pd.to_datetime(f.t_start_ms, unit="ms").dt.date
    by_file = {fi: g for fi, g in f.groupby("file_idx")}

    def partner_of(r):
        for c in ("partner_receiving_from", "partner_giving_to"):
            v = r[c]
            if pd.notna(v) and v >= 0:
                return int(v)
        return None

    ia, ib, ys = [], [], []
    linked = f[((f.partner_receiving_from.notna()) & (f.partner_receiving_from >= 0)) |
               ((f.partner_giving_to.notna()) & (f.partner_giving_to >= 0))]

    for _, a in linked.iterrows():
        pid = partner_of(a)
        if pid is None or pid not in by_file:
            continue
        pg = by_file[pid]
        j = (pg.t_start_ms - a.t_start_ms).abs().idxmin()
        ia.append(a.name); ib.append(j); ys.append(1.0)

        ptype = pg.vehicle_type.iloc[0]
        cand = f[(f.date == a.date) & (f.vehicle_type == ptype) &
                 (f.file_idx != a.file_idx) & (f.file_idx != pid)]
        if len(cand):
            ia.append(a.name)
            ib.append(cand.sample(1, random_state=rng.randint(2 ** 31)).index[0])
            ys.append(0.0)

    return np.array(ia), np.array(ib), np.array(ys, dtype=np.float32)


class PairDS(Dataset):
    def __init__(self, xa, xb, dist, y, fa=None, fb=None, finetune=False):
        self.xa, self.xb = xa, xb
        self.dist, self.y = dist, y
        self.fa, self.fb, self.finetune = fa, fb, finetune
        if finetune:
            from torchvision import transforms
            self.tf = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.y)

    def _img(self, fn):
        from PIL import Image
        if not fn:
            return torch.zeros(3, 224, 224)
        return self.tf(Image.open(IMG_DIR / fn).convert("RGB"))

    def __getitem__(self, i):
        out = [torch.from_numpy(self.xa[i]).float(),
               torch.from_numpy(self.xb[i]).float(),
               torch.tensor([self.dist[i]], dtype=torch.float32),
               torch.tensor(self.y[i], dtype=torch.float32)]
        if self.finetune:
            out += [self._img(self.fa[i]), self._img(self.fb[i])]
        return tuple(out)


# ═══════════════════════════════════════════════════════════════════════════
# Model
# ═══════════════════════════════════════════════════════════════════════════

class SiamesePairing(nn.Module):
    """Shared per-vehicle tower, then a joint head over [h_a || h_b || dist]."""

    def __init__(self, n_in, hidden=128, dropout=0.3, finetune=False):
        super().__init__()
        self.tower = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU())
        self.finetune = finetune
        h = hidden * 2 + 1
        if finetune:
            import torchvision
            net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
            for p in net.parameters():
                p.requires_grad = False
            for p in net.layer4.parameters():
                p.requires_grad = True
            net.fc = nn.Identity()
            self.cnn = net                      # shared across both vehicles
            h += 512 * 2
        self.head = nn.Sequential(
            nn.Linear(h, 64), nn.ReLU(), nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1))

    def forward(self, xa, xb, dist, ima=None, imb=None):
        z = [self.tower(xa), self.tower(xb), dist]
        if self.finetune:
            z += [self.cnn(ima), self.cnn(imb)]
        return self.head(torch.cat(z, dim=1)).squeeze(-1)


# ═══════════════════════════════════════════════════════════════════════════

def run_fold(tr_ds, te_ds, n_in, args, device, pos_w):
    model = SiamesePairing(n_in, args.hidden, args.dropout,
                           finetune=args.image_mode == "finetune").to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w.to(device))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.wd)
    tr = DataLoader(tr_ds, args.batch_size, shuffle=True,
                    num_workers=args.workers, pin_memory=True)
    te = DataLoader(te_ds, args.batch_size, shuffle=False,
                    num_workers=args.workers, pin_memory=True)

    for _ in range(args.epochs):
        model.train()
        for batch in tr:
            xa, xb, d, y = [t.to(device, non_blocking=True) for t in batch[:4]]
            ims = [t.to(device, non_blocking=True) for t in batch[4:]] or [None, None]
            opt.zero_grad()
            loss = crit(model(xa, xb, d, *ims), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for batch in te:
            xa, xb, d, y = [t.to(device) for t in batch[:4]]
            ims = [t.to(device) for t in batch[4:]] or [None, None]
            P.append(torch.sigmoid(model(xa, xb, d, *ims)).cpu().numpy())
            Y.append(y.cpu().numpy())
    return np.concatenate(P), np.concatenate(Y)


def main(args):
    set_seeds(42)
    device = get_device()
    Path("outputs/metrics").mkdir(parents=True, exist_ok=True)

    f, img = load_base()
    ia, ib, y = build_pairs(f)
    if len(y) < 50:
        print("  Not enough real pairs found — aborting."); return

    gps_cols = [c for c in f.columns
                if c not in DROP_ALWAYS + ["date", "_b", "lat", "lon",
                                           "_img", "_hasimg", "_fname"]]
    G = f[gps_cols].fillna(0).values.astype(np.float32)
    H = f["_hasimg"].values.astype(np.float32)[:, None]
    if args.image_mode == "none":
        img = np.zeros_like(img)
        H = np.zeros_like(H)

    both = (f["_hasimg"].values[ia] > 0) & (f["_hasimg"].values[ib] > 0)
    print("=" * 78)
    print("  TASK B — cross-vehicle pairing (siamese, GPS + imagery)")
    print("=" * 78)
    print(f"  device            : {device}")
    print(f"  image mode        : {args.image_mode}")
    print(f"  pairs             : {len(y):,}  "
          f"(positives {int(y.sum()):,}, negatives {int(len(y)-y.sum()):,})")
    print(f"  pairs with BOTH vehicles imaged : {int(both.sum()):,} "
          f"({both.mean()*100:.1f}%)")
    if args.require_both_images:
        keep = both
        ia, ib, y = ia[keep], ib[keep], y[keep]
        print(f"  --require_both_images → keeping {len(y):,} pairs")

    dist_m = haversine_m(f.lat.values[ia], f.lon.values[ia],
                         f.lat.values[ib], f.lon.values[ib])
    dist_m = np.nan_to_num(dist_m, nan=9999.0)
    print(f"  pair distance (m) : median {np.median(dist_m):.1f}  "
          f"pos {np.median(dist_m[y==1]):.1f}  neg {np.median(dist_m[y==0]):.1f}")
    # feed log-distance: raw metres span 1 -> ~23,000, and that dynamic range
    # destabilises the head next to standardised features
    dist = np.log1p(dist_m).astype(np.float32)

    groups = f.vehicle_id.values[ia]
    fa, fb = f["_fname"].values[ia], f["_fname"].values[ib]
    store = {k: [] for k in ["roc", "pr", "f1", "acc", "prec", "rec"]}

    for k, (tr, te) in enumerate(GroupKFold(n_splits=args.kfold)
                                 .split(np.arange(len(y)), y, groups), 1):
        # Clip after scaling: spd_sim in activity_features.csv reaches -9.79e6
        # on 4,638 rows (a similarity that should satisfy |.|<=1), giving it
        # std ~1.8e5 and destabilising training. +/-10 sigma keeps the rows.
        sc = StandardScaler().fit(np.vstack([G[ia[tr]], G[ib[tr]]]))
        Ga = np.clip(sc.transform(G[ia]), -10, 10)
        Gb = np.clip(sc.transform(G[ib]), -10, 10)
        Xa = np.hstack([Ga, img[ia], H[ia]]).astype(np.float32)
        Xb = np.hstack([Gb, img[ib], H[ib]]).astype(np.float32)
        ds = lambda ii: PairDS(Xa[ii], Xb[ii], dist[ii], y[ii],
                               fa[ii], fb[ii], args.image_mode == "finetune")
        pw = torch.tensor([(len(tr) - y[tr].sum()) / max(y[tr].sum(), 1)]).clamp(0.5, 10.0)

        p, yy = run_fold(ds(tr), ds(te), Xa.shape[1], args, device, pw)
        pred = (p >= 0.5).astype(int)
        store["roc"].append(roc_auc_score(yy, p) if yy.min() != yy.max() else np.nan)
        store["pr"].append(average_precision_score(yy, p))
        store["f1"].append(f1_score(yy, pred, zero_division=0))
        store["acc"].append(accuracy_score(yy, pred))
        store["prec"].append(precision_score(yy, pred, zero_division=0))
        store["rec"].append(recall_score(yy, pred, zero_division=0))
        print(f"  fold {k}/{args.kfold}  ROC {store['roc'][-1]:.3f}  "
              f"PR {store['pr'][-1]:.3f}  F1 {store['f1'][-1]:.3f}")

    res = {k: [float(np.nanmean(v)), float(np.nanstd(v))] for k, v in store.items()}
    res["prevalence"] = float(y.mean())
    print(f"\n  PAIRING  ROC {res['roc'][0]:.3f}±{res['roc'][1]:.3f}   "
          f"PR {res['pr'][0]:.3f}   F1 {res['f1'][0]:.3f}   "
          f"acc {res['acc'][0]:.3f}   (prevalence {res['prevalence']:.3f})")

    dest = f"outputs/metrics/taskB_siamese_{args.image_mode}.json"
    with open(dest, "w") as fh:
        json.dump({"config": vars(args), "results": res}, fh, indent=2)
    print(f"\n  → {dest}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image_mode", choices=["frozen", "finetune", "none"],
                   default="frozen")
    p.add_argument("--kfold", type=int, default=5)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--require_both_images", action="store_true",
                   help="keep only pairs where both vehicles have imagery")
    main(p.parse_args())
