#!/usr/bin/env python3
"""
MODEL 2 / TASK A — multi-label combine state from GPS sequence + satellite imagery.

Two sigmoid heads on a shared BiLSTM, so a combine can carry both labels at
once (the whole point of the multi-label framing):

  head "unload"   REAL label. Positive when any GPS second inside the window
                  carries a decoded transfer link (df_full.partner_giving_to).
                  Prevalence ~10.6% of combine windows.

  head "harvest"  DERIVED label. The project's threshold indicator,
                  `infield_ratio > 0.5 AND 0.045 <= speed_mean <= 5.0`.
                  There is no recorded harvesting state in the archive.

  ------------------------------------------------------------------------
  READ THIS BEFORE REPORTING THE HARVEST HEAD
  The harvest label IS a function of speed_mean and infield_ratio. Leaving
  those columns in the GPS features makes that head circular -- it scores
  ROC 1.000 because the inputs contain the label's definition, not because
  the model learned anything. Pass --drop-harvest-defining-feats to remove
  them. Even then it stays ~0.98, because acc_*/spd_sim/straightness
  reconstruct motion state; the label is ~83% prevalent and carries little
  information either way. Recommended framing: report the UNLOAD head as the
  result, and use the harvest head only to characterise *when* detected
  unloading happens on-the-go. Do not headline a harvest accuracy.

  Also note: imagery exists almost exclusively for in-field windows (98.6%),
  so on the imaged subset the harvest label is 98.8% positive -- an all-yes
  predictor scores F1 0.994 there. Another reason the unload head is the
  one to report.
  ------------------------------------------------------------------------

INPUT PER TIMESTEP
  [ 32 GPS window features  ||  512-d image embedding  ||  has_image flag ]
  A sample is one window plus the --seq_len windows of history before it
  (windows are 30 s apart, so seq_len 40 = 20 min, matching Model 1).

IMAGE MODES
  --image_mode frozen    cached ResNet-18 embeddings for every timestep.
                         Cheap. This is the default.
  --image_mode finetune  the LAST timestep's PNG goes through a trainable
                         ResNet-18 (last block unfrozen); earlier timesteps
                         still use cached embeddings. Encoding all 40 frames
                         per sample would be ~2,500 images per batch, which
                         is why only the predicted frame is trainable.
  --image_mode none      ablation arm: GPS only, image channels zeroed.

Splits: 5-fold GroupKFold on vehicle_id -- no combine in both train and test.

Usage (server):
  python scripts/15_taskA_bilstm_multimodal.py --image_mode frozen
  python scripts/15_taskA_bilstm_multimodal.py --image_mode none
  python scripts/15_taskA_bilstm_multimodal.py --image_mode finetune --epochs 30
  python scripts/15_taskA_bilstm_multimodal.py --drop-harvest-defining-feats

Output:
  outputs/metrics/taskA_bilstm_<image_mode>.json
"""
import sys, json, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             accuracy_score, precision_score, recall_score)

from src.utils.gpu_utils import get_device, set_seeds

FEATS_CSV = "data/processed/activity_features.csv"
RAW_PKL = "data/processed/df_full.pkl"
# Portable export of the handful of raw columns these scripts need. A pickle
# written under numpy 2.x cannot be unpickled under numpy 1.x ("No module
# named 'numpy._core'"), so prefer the version-neutral gzip CSV when present.
RAW_COMPACT = "data/processed/df_compact.csv.gz"
IMG_FEATS = "data/processed/img_features.npy"
IMG_MANIFEST = "data/images/labels.csv"
IMG_DIR = Path("data/images")

# columns that are identifiers / labels / leakage, never model inputs
DROP_ALWAYS = ["file_idx", "vehicle_id", "vehicle_type", "t_start_ms", "t_end_ms",
               "activity_label", "activity_name", "gt_ratio", "is_gt_window",
               "partner_receiving_from", "partner_giving_to"]

# columns that literally define the harvest indicator
HARVEST_DEFINING = (["speed_mean", "speed_std", "speed_max", "speed_min",
                     "idle_ratio", "dist_total_m", "infield_ratio"] +
                    [f"spd_bin_{i}" for i in range(8)])

WINDOW_STRIDE_MS = 30_000


def load_raw():
    """Raw GPS columns, from the portable export if it exists."""
    if Path(RAW_COMPACT).exists():
        return pd.read_csv(RAW_COMPACT)
    return pd.read_pickle(RAW_PKL)


# ═══════════════════════════════════════════════════════════════════════════
# Data
# ═══════════════════════════════════════════════════════════════════════════

def load_windows(drop_harvest_feats: bool):
    """Combine windows with both labels, image embeddings and a has_image flag."""
    f = pd.read_csv(FEATS_CSV)
    f = f[f.vehicle_type == "Combine"].copy()
    f = f.sort_values(["vehicle_id", "t_start_ms"]).reset_index(drop=True)

    # ── REAL unload label from decoded transfer links ──────────────────────
    raw = load_raw()
    raw = raw[(raw.vehicle_type == "Combine") & raw.partner_giving_to.notna()]
    give_buckets = set(
        (fi, int(t // WINDOW_STRIDE_MS))
        for fi, t in zip(raw.file_idx.values, raw.gps_time_ms.values)
    )
    b = (f.t_start_ms // WINDOW_STRIDE_MS).astype("int64").values
    # a 60 s window spans two 30 s buckets
    f["y_unload"] = [int((fi, x) in give_buckets or (fi, x + 1) in give_buckets)
                     for fi, x in zip(f.file_idx.values, b)]

    # ── DERIVED harvest indicator ──────────────────────────────────────────
    f["y_harvest"] = ((f.infield_ratio > 0.5) &
                      (f.speed_mean >= 0.045) &
                      (f.speed_mean <= 5.0)).astype(int)

    # ── image embeddings joined on (file_idx, t_start_ms) ──────────────────
    man = pd.read_csv(IMG_MANIFEST).reset_index().rename(columns={"index": "_row"})
    emb = np.load(IMG_FEATS)
    key = f[["file_idx", "t_start_ms"]].merge(
        man[["file_idx", "t_start_ms", "_row", "filename"]],
        on=["file_idx", "t_start_ms"], how="left")
    has_img = key._row.notna().values
    img = np.zeros((len(f), emb.shape[1]), dtype=np.float32)
    img[has_img] = emb[key._row[has_img].astype(int).values]
    fnames = key.filename.fillna("").values

    gps_cols = [c for c in f.columns
                if c not in DROP_ALWAYS + ["y_unload", "y_harvest"]]
    if drop_harvest_feats:
        gps_cols = [c for c in gps_cols if c not in HARVEST_DEFINING]

    return f, gps_cols, img, has_img.astype(np.float32), fnames


def build_sequences(f, seq_len):
    """Index sequences of consecutive windows within each vehicle.

    Returns an (N, seq_len) int array of row indices; the label of a sequence
    is the label of its LAST row. Sequences that straddle a recording gap
    (window spacing != 30 s) are discarded rather than silently bridged.
    """
    seqs = []
    for _, g in f.groupby("vehicle_id", sort=False):
        idx = g.index.values
        t = g.t_start_ms.values
        contiguous = np.concatenate([[True], np.diff(t) == WINDOW_STRIDE_MS])
        run = 0
        for i in range(len(idx)):
            run = run + 1 if contiguous[i] else 1
            if run >= seq_len:
                seqs.append(idx[i - seq_len + 1: i + 1])
    return np.array(seqs, dtype=np.int64)


class SeqDS(Dataset):
    """Sequence of [gps || image || has_image] with two binary targets."""

    def __init__(self, seqs, gps, img, hasimg, y_u, y_h,
                 fnames=None, finetune=False):
        self.seqs = seqs
        self.gps = gps
        self.img = img
        self.hasimg = hasimg
        self.y_u = y_u
        self.y_h = y_h
        self.fnames = fnames
        self.finetune = finetune
        if finetune:
            from torchvision import transforms
            self.tf = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, i):
        rows = self.seqs[i]
        last = rows[-1]
        x = np.concatenate([self.gps[rows],
                            self.img[rows],
                            self.hasimg[rows][:, None]], axis=1)
        out = [torch.from_numpy(x).float(),
               torch.tensor([self.y_u[last], self.y_h[last]], dtype=torch.float32)]
        if self.finetune:
            from PIL import Image
            fn = self.fnames[last]
            if fn:
                im = self.tf(Image.open(IMG_DIR / fn).convert("RGB"))
            else:
                im = torch.zeros(3, 224, 224)
            out.append(im)
        return tuple(out)


# ═══════════════════════════════════════════════════════════════════════════
# Model
# ═══════════════════════════════════════════════════════════════════════════

class TaskABiLSTM(nn.Module):
    """BiLSTM over [gps || image] with two independent sigmoid heads.

    In finetune mode a trainable ResNet-18 encodes the predicted frame and its
    embedding is concatenated to the pooled sequence representation.
    """

    def __init__(self, n_in, hidden=256, layers=2, dropout=0.35, finetune=False):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True,
                            bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.finetune = finetune
        head_in = hidden * 2
        if finetune:
            import torchvision
            net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
            for p in net.parameters():
                p.requires_grad = False
            for p in net.layer4.parameters():   # unfreeze last block only
                p.requires_grad = True
            net.fc = nn.Identity()
            self.cnn = net
            head_in += 512
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(head_in, 128), nn.ReLU(),
            nn.Dropout(dropout * 0.5), nn.Linear(128, 2))

    def forward(self, x, img=None):
        h, _ = self.lstm(x)
        z = h[:, -1, :]                      # final timestep = predicted window
        if self.finetune:
            z = torch.cat([z, self.cnn(img)], dim=1)
        return self.head(z)


# ═══════════════════════════════════════════════════════════════════════════
# Train / evaluate
# ═══════════════════════════════════════════════════════════════════════════

def _predict(model, dl, args, device):
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for batch in dl:
            if args.image_mode == "finetune":
                x, y, im = batch
                im = im.to(device)
            else:
                x, y = batch
                im = None
            P.append(torch.sigmoid(model(x.to(device), im)).cpu().numpy())
            Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def run_fold(tr_ds, va_ds, te_ds, n_in, args, device, pos_w):
    """Train with validation-based early stopping, then score the best epoch.

    Without this the model reports whatever the final epoch happened to
    produce, which on ~10k sequences overfits badly. Selection watches
    validation PR-AUC on the unload head -- PR-AUC rather than F1 or accuracy
    because the positive class is ~11%, where F1 is threshold-sensitive and
    accuracy is dominated by the negatives.
    """
    from copy import deepcopy

    model = TaskABiLSTM(n_in, args.hidden, args.layers, args.dropout,
                        finetune=args.image_mode == "finetune").to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w.to(device))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=args.wd)
    mk_dl = lambda ds, sh: DataLoader(ds, args.batch_size, shuffle=sh,
                                      num_workers=args.workers, pin_memory=True)
    tr_dl, va_dl, te_dl = mk_dl(tr_ds, True), mk_dl(va_ds, False), mk_dl(te_ds, False)

    best, best_state, bad, best_ep = -1.0, None, 0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        for batch in tr_dl:
            if args.image_mode == "finetune":
                x, y, im = batch
                im = im.to(device, non_blocking=True)
            else:
                x, y = batch
                im = None
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            loss = crit(model(x, im), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        vp, vy = _predict(model, va_dl, args, device)
        # if the val split happens to hold no positives, PR-AUC is undefined
        m = (average_precision_score(vy[:, 0], vp[:, 0])
             if vy[:, 0].min() != vy[:, 0].max() else float("nan"))
        if np.isnan(m):
            continue
        if m > best:
            best, best_ep, bad = m, ep, 0
            best_state = deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return _predict(model, te_dl, args, device) + (best_ep, best)


def score(y, p, name, store):
    pred = (p >= 0.5).astype(int)
    store.setdefault(name, {k: [] for k in
                            ["roc", "pr", "f1", "acc", "prec", "rec", "prev"]})
    s = store[name]
    s["roc"].append(roc_auc_score(y, p) if y.min() != y.max() else float("nan"))
    s["pr"].append(average_precision_score(y, p))
    s["f1"].append(f1_score(y, pred, zero_division=0))
    s["acc"].append(accuracy_score(y, pred))
    s["prec"].append(precision_score(y, pred, zero_division=0))
    s["rec"].append(recall_score(y, pred, zero_division=0))
    s["prev"].append(float(y.mean()))


def main(args):
    set_seeds(42)
    # Apple's MPS backend returns NaN from this LSTM within one epoch on the
    # same inputs that train cleanly on CPU and CUDA, so --device lets a Mac
    # fall back. On the CUDA server the default is correct.
    device = torch.device(args.device) if args.device else get_device()
    Path("outputs/metrics").mkdir(parents=True, exist_ok=True)

    f, gps_cols, img, hasimg, fnames = load_windows(args.drop_harvest_defining_feats)
    if args.image_mode == "none":
        img = np.zeros_like(img)
        hasimg = np.zeros_like(hasimg)

    seqs = build_sequences(f, args.seq_len)
    print("=" * 78)
    print("  TASK A — multi-label combine state (BiLSTM, GPS + imagery)")
    print("=" * 78)
    print(f"  device          : {device}")
    print(f"  image mode      : {args.image_mode}")
    print(f"  gps features    : {len(gps_cols)}"
          f"{'  (harvest-defining columns dropped)' if args.drop_harvest_defining_feats else ''}")
    print(f"  windows         : {len(f):,}   sequences: {len(seqs):,}"
          f"   seq_len {args.seq_len} ({args.seq_len*30/60:.0f} min)")
    print(f"  unload  prev    : {f.y_unload.mean()*100:5.2f}%   (REAL transfer records)")
    print(f"  harvest prev    : {f.y_harvest.mean()*100:5.2f}%   (derived indicator)")
    print(f"  windows imaged  : {int(hasimg.sum()):,} / {len(f):,}")

    y_u = f.y_unload.values.astype(np.float32)
    y_h = f.y_harvest.values.astype(np.float32)
    groups = f.vehicle_id.values[seqs[:, -1]]
    n_in = len(gps_cols) + img.shape[1] + 1

    gps_raw = f[gps_cols].fillna(0).values.astype(np.float32)

    store = {}
    for k, (tr, te) in enumerate(GroupKFold(n_splits=args.kfold)
                                 .split(seqs, y_u[seqs[:, -1]], groups), 1):
        # scaler fit on training rows only, so test statistics never leak.
        # Clipping afterwards is not cosmetic: spd_sim in activity_features.csv
        # reaches -9.79e6 (it is a similarity, so |.|<=1 was intended) on 4,638
        # rows, which gives it std ~1.8e5 and sends the LSTM to NaN within one
        # epoch. Clipping to +/-10 sigma keeps those rows usable instead of
        # dropping them.
        sc = StandardScaler().fit(gps_raw[seqs[tr].ravel()])
        gps_std = np.clip(sc.transform(gps_raw), -10, 10).astype(np.float32)

        mk = lambda ii: SeqDS(seqs[ii], gps_std, img, hasimg, y_u, y_h,
                              fnames, args.image_mode == "finetune")

        # carve validation out of TRAIN by vehicle, so early stopping never
        # sees a vehicle that appears in the test fold
        gtr = groups[tr]
        sub_tr, sub_va = next(GroupShuffleSplit(
            n_splits=1, test_size=args.val_frac, random_state=42
        ).split(tr, y_u[seqs[tr][:, -1]], gtr))
        tr_i, va_i = tr[sub_tr], tr[sub_va]
        assert not (set(groups[tr_i]) & set(groups[te])), "group leakage!"
        assert not (set(groups[va_i]) & set(groups[te])), "group leakage!"

        y_tr = y_u[seqs[tr_i][:, -1]]
        pw = torch.tensor([
            (len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1),
            1.0,
        ]).clamp(0.5, 10.0)

        p, y, best_ep, best_va = run_fold(mk(tr_i), mk(va_i), mk(te),
                                          n_in, args, device, pw)
        score(y[:, 0], p[:, 0], "unload", store)
        score(y[:, 1], p[:, 1], "harvest", store)
        u = store["unload"]
        print(f"  fold {k}/{args.kfold}  "
              f"[best ep {best_ep:>2d}, val PR {best_va:.3f}]  "
              f"unload ROC {u['roc'][-1]:.3f} PR {u['pr'][-1]:.3f} "
              f"F1 {u['f1'][-1]:.3f} acc {u['acc'][-1]:.3f} | "
              f"harvest ROC {store['harvest']['roc'][-1]:.3f} "
              f"acc {store['harvest']['acc'][-1]:.3f}")

    out = {}
    print()
    for head, s in store.items():
        out[head] = {k: [float(np.nanmean(v)), float(np.nanstd(v))]
                     for k, v in s.items()}
        r = out[head]
        r["accuracy_lift_over_always_negative"] = [
            float(r["acc"][0] - (1 - r["prev"][0])), 0.0]
        print(f"  {head.upper():8s} ROC {r['roc'][0]:.3f}±{r['roc'][1]:.3f}   "
              f"PR {r['pr'][0]:.3f}±{r['pr'][1]:.3f}   "
              f"F1 {r['f1'][0]:.3f}±{r['f1'][1]:.3f}")
        print(f"           accuracy {r['acc'][0]:.3f}±{r['acc'][1]:.3f}   "
              f"vs always-negative {1-r['prev'][0]:.3f}   "
              f"(gain {r['acc'][0]-(1-r['prev'][0]):+.3f})   "
              f"prevalence {r['prev'][0]:.3f}")
    if not args.drop_harvest_defining_feats:
        print("\n  NOTE: harvest head included its own defining features "
              "(speed/in-field) — treat its scores as circular, not as a result.")

    dest = f"outputs/metrics/taskA_bilstm_{args.image_mode}.json"
    with open(dest, "w") as fh:
        json.dump({"config": vars(args), "results": out}, fh, indent=2)
    print(f"\n  → {dest}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image_mode", choices=["frozen", "finetune", "none"],
                   default="frozen")
    p.add_argument("--seq_len", type=int, default=40, help="windows of history (30s each)")
    p.add_argument("--kfold", type=int, default=5)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.35)
    p.add_argument("--patience", type=int, default=8,
                   help="stop after N epochs with no validation PR-AUC gain")
    p.add_argument("--val_frac", type=float, default=0.2,
                   help="fraction of TRAIN vehicles held out for early stopping")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None,
                   help="force a device, e.g. cpu / cuda / cuda:0. Default: auto")
    p.add_argument("--drop-harvest-defining-feats", action="store_true",
                   dest="drop_harvest_defining_feats",
                   help="remove speed/in-field columns so the harvest head "
                        "is not circular")
    main(p.parse_args())
