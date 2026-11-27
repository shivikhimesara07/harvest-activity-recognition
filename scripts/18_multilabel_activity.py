#!/usr/bin/env python3
"""
MODEL 2 — Multi-label activity recognition (GPS + satellite imagery).

Model 1 emits ONE mutually-exclusive label per window, so it structurally cannot
say "this combine is harvesting AND unloading at the same time". This model has
four INDEPENDENT sigmoid heads, so a window can carry several labels at once.

  LABEL PROVENANCE — this distinction governs how each head may be reported
  ---------------------------------------------------------------------------
  Loading     REAL. Window overlaps a decoded partner_receiving_from link.
              1,896 positives (6.7%). Grain karts and trucks.
  Unloading   REAL. Window overlaps a decoded partner_giving_to link.
              1,864 positives (6.6%). Combines and grain karts.
  Harvesting  DERIVED. `vehicle=Combine AND infield_ratio>0.5 AND
              0.045<=speed_mean<=5.0`. Nothing in the archive records a
              harvesting state; this is the operational definition used by
              Zhang et al. (2017). 9,318 positives (32.7%).
  Idle        DERIVED. `speed_mean<0.045 AND not transferring`.
              10,933 positives (38.4%).

  Because speed_mean and infield_ratio are also model INPUTS, the Harvesting
  and Idle heads reproduce their own definitions and score near 1.0 by
  construction. Report those two as AGREEMENT WITH THE DEFINITION, never as
  detection accuracy. The Loading and Unloading heads are the real results.
  --drop-derived-defining-feats removes the defining columns if you want the
  derived heads to be non-trivial (expect ~0.98 anyway -- any motion feature
  reconstructs motion state).

DUAL-ACTIVITY OUTPUT
  The combination the paper cares about is Harvesting AND Unloading on a
  combine: 1,085 windows. It is reported separately, computed from the two
  heads jointly. Its difficulty is carried almost entirely by the Unloading
  head, since Harvesting is near-deterministic -- state that when reporting it.

IMAGE FEATURES
  --image_feats selects which embeddings to use:
    data/processed/img_features.npy           <- DEFAULT, but produced by a CNN
                                                 trained on these same activity
                                                 labels (see script 17). Results
                                                 on it are leakage-inflated.
    data/processed/img_features_imagenet.npy  <- clean, from script 17.
  Run --image_mode none / frozen for the ablation; the none-vs-frozen gap is
  the imagery contribution, and it is only trustworthy on clean features.

Splits: 5-fold GroupKFold on vehicle_id, asserted, so no vehicle is in both
train and test.

Usage:
  python scripts/18_multilabel_activity.py --image_mode none
  python scripts/18_multilabel_activity.py --image_mode frozen \
      --image_feats data/processed/img_features_imagenet.npy
Output:
  outputs/metrics/multilabel_activity_<image_mode>.json
"""
import sys, json, argparse
from copy import deepcopy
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
RAW_COMPACT = "data/processed/df_compact.csv.gz"   # numpy-version-proof export
IMG_MANIFEST = "data/images/labels.csv"

CLASSES = ["Harvesting", "Loading", "Unloading", "Idle"]
REAL = {"Loading", "Unloading"}            # observed; the rest are definitions

DROP_ALWAYS = ["file_idx", "vehicle_id", "vehicle_type", "t_start_ms", "t_end_ms",
               "activity_label", "activity_name", "gt_ratio", "is_gt_window",
               "partner_receiving_from", "partner_giving_to"]

# columns that literally define the Harvesting / Idle indicators
DERIVED_DEFINING = (["speed_mean", "speed_std", "speed_max", "speed_min",
                     "idle_ratio", "dist_total_m", "infield_ratio"] +
                    [f"spd_bin_{i}" for i in range(8)])

STRIDE_MS = 30_000


def load_raw():
    if Path(RAW_COMPACT).exists():
        return pd.read_csv(RAW_COMPACT)
    return pd.read_pickle(RAW_PKL)


def build(args):
    f = pd.read_csv(FEATS_CSV).reset_index(drop=True)

    raw = load_raw()
    raw["_b"] = (raw.gps_time_ms // STRIDE_MS).astype("int64")
    give = set(zip(raw.loc[raw.partner_giving_to.notna(), "file_idx"],
                   raw.loc[raw.partner_giving_to.notna(), "_b"]))
    recv = set(zip(raw.loc[raw.partner_receiving_from.notna(), "file_idx"],
                   raw.loc[raw.partner_receiving_from.notna(), "_b"]))

    b = (f.t_start_ms // STRIDE_MS).astype("int64").values
    fi = f.file_idx.values
    # a 60 s window spans two 30 s buckets
    f["Unloading"] = [int((a, x) in give or (a, x + 1) in give) for a, x in zip(fi, b)]
    f["Loading"] = [int((a, x) in recv or (a, x + 1) in recv) for a, x in zip(fi, b)]
    f["Harvesting"] = ((f.vehicle_type == "Combine") & (f.infield_ratio > 0.5) &
                       (f.speed_mean.between(0.045, 5.0))).astype(int)
    f["Idle"] = ((f.speed_mean < 0.045) & (f.Unloading == 0) &
                 (f.Loading == 0)).astype(int)

    man = pd.read_csv(IMG_MANIFEST).reset_index().rename(columns={"index": "_row"})
    emb = np.load(args.image_feats)
    if len(emb) != len(man):
        # rows index the manifest positionally, so a stale feature file
        # (e.g. the 11,163-row img_features.npy against the 28,473-row manifest
        # rendered for all windows) would silently pair windows with the
        # wrong images
        sys.exit(f"  ERROR: {args.image_feats} has {len(emb)} rows but "
                 f"{IMG_MANIFEST} has {len(man)}. Features must be extracted from "
                 f"the current manifest (script 17).")
    key = f[["file_idx", "t_start_ms"]].merge(
        man[["file_idx", "t_start_ms", "_row"]], on=["file_idx", "t_start_ms"], how="left")
    has = key._row.notna().values
    img = np.zeros((len(f), emb.shape[1]), dtype=np.float32)
    img[has] = emb[key._row[has].astype(int).values]

    # Images were rendered mostly for labelled windows: 97.9% of imaged truck
    # windows are Loading (vs 1.3% of non-imaged), 60.9% of imaged kart
    # windows (vs 6.7%). With is_truck/is_kart among the inputs, merely HAVING
    # an image -- or an all-zero embedding standing in for a missing one --
    # gives the label away. --imaged_only restricts every arm to windows that
    # have an image, so presence carries no information and the none-vs-frozen
    # comparison is fair. Decided from the manifest, before image_mode zeroes
    # anything, so both arms see exactly the same rows.
    if args.imaged_only:
        keep = has.copy()
        f, img, has = f[keep].reset_index(drop=True), img[keep], has[keep]

    if args.image_mode == "none":
        img[:] = 0.0
        has = np.zeros(len(f), dtype=bool)

    cols = [c for c in f.columns if c not in DROP_ALWAYS + CLASSES]
    if args.drop_derived_defining_feats:
        cols = [c for c in cols if c not in DERIVED_DEFINING]
    return f, cols, img, has.astype(np.float32)


class DS(Dataset):
    def __init__(self, x, y):
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class MultiLabelNet(nn.Module):
    """Late fusion: [gps || image || has_image] -> shared trunk -> 4 sigmoid heads."""

    def __init__(self, n_in, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout / 2),
            nn.Linear(hidden // 2, len(CLASSES)))

    def forward(self, x):
        return self.net(x)


def predict(model, dl, device):
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for x, y in dl:
            P.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
            Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def run_fold(tr, va, te, n_in, args, device, pos_w):
    """Early stopping on mean validation PR-AUC of the REAL heads only -- the
    derived heads are near-deterministic and would dominate the signal."""
    model = MultiLabelNet(n_in, args.hidden, args.dropout).to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    mk = lambda ds, sh: DataLoader(ds, args.batch_size, shuffle=sh,
                                   num_workers=args.workers)
    tr_dl, va_dl, te_dl = mk(tr, True), mk(va, False), mk(te, False)
    real_idx = [CLASSES.index(c) for c in CLASSES if c in REAL]

    best, best_state, bad, best_ep = -1.0, None, 0, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        for x, y in tr_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        vp, vy = predict(model, va_dl, device)
        scores = [average_precision_score(vy[:, j], vp[:, j])
                  for j in real_idx if vy[:, j].min() != vy[:, j].max()]
        if not scores:
            continue
        m = float(np.mean(scores))
        if m > best:
            best, best_ep, bad = m, ep, 0
            best_state = deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Per-class decision threshold, chosen on VALIDATION to maximise F1. With
    # pos_weight up to 10 on ~6% classes, a fixed 0.5 cutoff over-predicts:
    # accuracy fell below the always-negative baseline and dual-activity
    # precision sat at ~0.31. Test data never influences the choice.
    vp, vy = predict(model, va_dl, device)
    grid = np.linspace(0.05, 0.95, 91)
    thr = np.full(len(CLASSES), 0.5)
    for j in range(len(CLASSES)):
        if vy[:, j].min() == vy[:, j].max():
            continue
        f1s = [f1_score(vy[:, j], (vp[:, j] >= t).astype(int), zero_division=0)
               for t in grid]
        thr[j] = grid[int(np.argmax(f1s))]
    return predict(model, te_dl, device) + (best_ep, best, thr)


def main(args):
    set_seeds(42)
    device = torch.device(args.device) if args.device else get_device()
    Path("outputs/metrics").mkdir(parents=True, exist_ok=True)

    f, cols, img, has = build(args)
    y = f[CLASSES].values.astype(np.float32)
    groups = f.vehicle_id.values

    print("=" * 78)
    print("  MODEL 2 — Multi-label activity (4 independent heads)")
    print("=" * 78)
    print(f"  device       : {device}")
    print(f"  image mode   : {args.image_mode}   feats: {Path(args.image_feats).name}")
    print(f"  gps features : {len(cols)}"
          f"{'  (defining cols dropped)' if args.drop_derived_defining_feats else ''}")
    print(f"  windows      : {len(f):,}   imaged: {int(has.sum()):,}"
          f"{'   (--imaged_only: restricted to imaged windows)' if args.imaged_only else ''}")
    for j, c in enumerate(CLASSES):
        tag = "REAL    " if c in REAL else "derived "
        print(f"    {tag}{c:11s} {int(y[:, j].sum()):6d} positives ({y[:, j].mean()*100:5.2f}%)")
    dual = ((f.Harvesting == 1) & (f.Unloading == 1)).values
    print(f"  dual-activity (Harvesting AND Unloading): {int(dual.sum()):,}")

    gps_raw = f[cols].fillna(0).values.astype(np.float32)
    store = {c: {k: [] for k in ["roc", "pr", "f1", "acc", "prec", "rec", "prev"]}
             for c in CLASSES}
    dual_store = {k: [] for k in ["f1", "prec", "rec", "support"]}

    for k, (tr, te) in enumerate(GroupKFold(n_splits=args.kfold)
                                 .split(gps_raw, y[:, 2], groups), 1):
        sub_tr, sub_va = next(GroupShuffleSplit(
            n_splits=1, test_size=args.val_frac, random_state=42
        ).split(tr, y[tr, 2], groups[tr]))
        tr_i, va_i = tr[sub_tr], tr[sub_va]
        assert not (set(groups[tr_i]) & set(groups[te])), "group leakage!"
        assert not (set(groups[va_i]) & set(groups[te])), "group leakage!"

        # clip after scaling: spd_sim reaches -9.79e6 on 4,638 rows
        sc = StandardScaler().fit(gps_raw[tr_i])
        g = np.clip(sc.transform(gps_raw), -10, 10).astype(np.float32)
        X = np.hstack([g, img, has[:, None]]).astype(np.float32)

        pw = torch.tensor([
            (len(tr_i) - y[tr_i, j].sum()) / max(y[tr_i, j].sum(), 1)
            for j in range(len(CLASSES))]).clamp(0.5, 10.0)

        p, yy, ep, va, thr = run_fold(DS(X[tr_i], y[tr_i]), DS(X[va_i], y[va_i]),
                                      DS(X[te], y[te]), X.shape[1], args, device, pw)

        for j, c in enumerate(CLASSES):
            yt, pr = yy[:, j], p[:, j]
            pred = (pr >= thr[j]).astype(int)
            s = store[c]
            s["roc"].append(roc_auc_score(yt, pr) if yt.min() != yt.max() else np.nan)
            s["pr"].append(average_precision_score(yt, pr))
            s["f1"].append(f1_score(yt, pred, zero_division=0))
            s["acc"].append(accuracy_score(yt, pred))
            s["prec"].append(precision_score(yt, pred, zero_division=0))
            s["rec"].append(recall_score(yt, pred, zero_division=0))
            s["prev"].append(float(yt.mean()))

        # dual-activity: both heads fire, versus both labels true
        dh = (p[:, 0] >= thr[0]) & (p[:, 2] >= thr[2])
        dt = dual[te]
        dual_store["f1"].append(f1_score(dt, dh, zero_division=0))
        dual_store["prec"].append(precision_score(dt, dh, zero_division=0))
        dual_store["rec"].append(recall_score(dt, dh, zero_division=0))
        dual_store["support"].append(int(dt.sum()))
        print(f"  fold {k}/{args.kfold} [ep {ep:>2d}, val PR {va:.3f}]  "
              f"Load PR {store['Loading']['pr'][-1]:.3f}  "
              f"Unload PR {store['Unloading']['pr'][-1]:.3f}  "
              f"dual F1 {dual_store['f1'][-1]:.3f}")

    out = {}
    print(f"\n  {'class':12s} {'ROC':>14s} {'PR-AUC':>14s} {'F1':>14s}   provenance")
    for c in CLASSES:
        r = {k: [float(np.nanmean(v)), float(np.nanstd(v))] for k, v in store[c].items()}
        r["provenance"] = "observed" if c in REAL else "derived_definition"
        out[c] = r
        tag = "REAL" if c in REAL else "derived (agreement, not detection)"
        print(f"  {c:12s} {r['roc'][0]:.3f}±{r['roc'][1]:.3f} "
              f"{r['pr'][0]:.3f}±{r['pr'][1]:.3f} "
              f"{r['f1'][0]:.3f}±{r['f1'][1]:.3f}   {tag}")
        print(f"  {'':12s} acc {r['acc'][0]:.3f}  vs always-negative "
              f"{1-r['prev'][0]:.3f}  (prevalence {r['prev'][0]:.3f})")

    out["dual_activity"] = {k: [float(np.mean(v)), float(np.std(v))]
                            for k, v in dual_store.items()}
    d = out["dual_activity"]
    print(f"\n  DUAL-ACTIVITY (Harvesting AND Unloading)")
    print(f"    F1 {d['f1'][0]:.3f}±{d['f1'][1]:.3f}   "
          f"precision {d['prec'][0]:.3f}   recall {d['rec'][0]:.3f}   "
          f"support {d['support'][0]:.0f}/fold")
    print("    Difficulty here is carried by the Unloading head; Harvesting is")
    print("    near-deterministic given its defining features. Say so when reporting.")

    if not args.drop_derived_defining_feats:
        print("\n  NOTE: Harvesting/Idle saw their own defining features "
              "(speed, in-field) — report those two as agreement, not accuracy.")
    if "imagenet" not in args.image_feats and args.image_mode != "none":
        print("  NOTE: using img_features.npy, which came from a CNN trained on "
              "these activity labels.\n        Re-run with "
              "data/processed/img_features_imagenet.npy (script 17) for a clean number.")

    tag = args.image_mode + ("_imagedonly" if args.imaged_only else "")
    if "imagenet" in args.image_feats and args.image_mode != "none":
        tag += "_imagenet"
    dest = f"outputs/metrics/multilabel_activity_{tag}.json"
    with open(dest, "w") as fh:
        json.dump({"config": vars(args), "results": out}, fh, indent=2)
    print(f"\n  → {dest}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image_mode", choices=["none", "frozen"], default="frozen")
    p.add_argument("--image_feats", default="data/processed/img_features_imagenet.npy")
    p.add_argument("--kfold", type=int, default=5)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--imaged_only", action="store_true",
                   help="evaluate only windows that have an image, so image "
                        "presence cannot leak the label (use for BOTH arms)")
    p.add_argument("--drop-derived-defining-feats", action="store_true",
                   dest="drop_derived_defining_feats")
    main(p.parse_args())
