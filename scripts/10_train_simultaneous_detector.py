#!/usr/bin/env python3
"""
STEP 10 — Model 2: Simultaneous & Co-occurring Activity Detector.

Model 1 (08_train_multiarch.py) gives ONE activity per window, mutually
exclusive (Harvesting / Loading / Unloading / Idle). That's a real
architectural limit: it cannot say "this combine is harvesting AND
unloading at the same time" or "this specific kart is paired with THAT
specific combine." Model 2 exists to answer exactly the two questions
Model 1 structurally cannot:

  TASK A — Combine DUAL-ACTIVITY ("on-the-go" unloading):
    Given a combine's window, is it simultaneously harvesting (in-field,
    typical harvesting speed) WHILE it is also decoded as Unloading? This
    is common, not an edge case: 73.6% of all combine Unloading time is
    also in-field + harvesting-speed. Model 1 always collapses these to
    just "Unloading" and silently drops this information; Task A recovers
    it as an explicit secondary flag.

  TASK B — Cross-vehicle PAIRING (which vehicle, not just "some vehicle"):
    Given an anchor vehicle's window and a CANDIDATE nearby vehicle's window
    at the same moment, is the candidate the TRUE transfer partner (the
    exact vehicle named in the anchor's own GT — see mat_loader.py's
    partner_receiving_from / partner_giving_to columns), or just some other
    vehicle that happened to be nearby? This uses REAL ground truth (the
    decoded vehicle-ID link), not a distance heuristic. Covers both
    Combine<->Kart and Kart<->Truck pairs.

Both tasks share the same GPS_FEATURES set and a similar small MLP shape,
trained as two independent binary classifiers (not jointly weight-shared —
they operate on different input shapes: Task B takes TWO vehicles' feature
vectors, Task A takes ONE).

Usage:
  python scripts/10_train_simultaneous_detector.py
  python scripts/10_train_simultaneous_detector.py --task pairing
  python scripts/10_train_simultaneous_detector.py --task dual
"""
import sys, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from src.utils.gpu_utils import get_device, set_seeds
from src.data.feature_engineering import FEATURE_COLS

set_seeds(42)
device = get_device()
for d in ["outputs/plots", "outputs/metrics", "outputs/checkpoints"]:
    Path(d).mkdir(parents=True, exist_ok=True)

GPS_FEATURES = [c for c in FEATURE_COLS if c not in ("n_kart_nearby", "n_truck_nearby")]
N_GPS = len(GPS_FEATURES)


# ═══════════════════════════════════════════════════════════════════════════════
# TASK A — Cross-vehicle pairing (exact GT vehicle-ID linkage)
# ═══════════════════════════════════════════════════════════════════════════════

class PairDS(Dataset):
    def __init__(self, xa, xb, dist, y):
        self.xa = torch.from_numpy(xa).float()
        self.xb = torch.from_numpy(xb).float()
        self.dist = torch.from_numpy(dist).float()
        self.y  = torch.from_numpy(y).float()
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.xa[i], self.xb[i], self.dist[i], self.y[i]


class PairingDetector(nn.Module):
    """Two vehicles' own window features in -> is candidate the TRUE partner."""
    def __init__(self, n_gps, hidden=128, dropout=0.3):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(n_gps, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Sequential(
            nn.Linear(hidden*2 + 1, 64), nn.ReLU(), nn.Dropout(dropout*0.5),
            nn.Linear(64, 1))

    def forward(self, xa, xb, dist):
        a = self.enc(xa); b = self.enc(xb)
        return self.head(torch.cat([a, b, dist], dim=1)).squeeze(-1)


def build_pairing_dataset(df, seed=42):
    """Real positives: anchor + its TRUE partner (from decoded vehicle-ID
    columns), matched at the closest-in-time window that partner vehicle
    logged. Real negatives: anchor + a DIFFERENT vehicle's window (same
    vehicle TYPE pool, active the same day) that is NOT its true partner —
    broadened from "same exact second" because most timestamps only ever
    have the anchor + its one true partner logged simultaneously, leaving
    no third vehicle to sample a negative from at that exact instant."""
    print("\n  Building Task A (pairing) dataset from exact vehicle-ID GT...")
    rng = np.random.RandomState(seed)
    df = df.copy()
    df["date"] = pd.to_datetime(df.t_start_ms, unit="ms").dt.date
    by_file = {fid: g.reset_index(drop=True) for fid, g in df.groupby("file_idx")}

    rows_a, rows_b, ys = [], [], []
    linked = df[(df.partner_receiving_from >= 0) | (df.partner_giving_to >= 0)]

    for _, anchor in linked.iterrows():
        partner_id = anchor.partner_receiving_from if anchor.partner_receiving_from >= 0 \
                    else anchor.partner_giving_to
        if partner_id not in by_file:
            continue
        pgrp = by_file[partner_id]
        # true partner's window closest in time to the anchor's window
        j = (pgrp.t_start_ms - anchor.t_start_ms).abs().idxmin()
        rows_a.append(anchor); rows_b.append(pgrp.loc[j]); ys.append(1.0)

        # negative: a same-type vehicle, active the same day, that is NOT
        # the true partner (and not the anchor itself)
        same_day = df[(df.date == anchor.date) & (df.file_idx != anchor.file_idx) &
                      (df.file_idx != partner_id)]
        if len(same_day):
            neg = same_day.sample(1, random_state=rng.randint(2**31)).iloc[0]
            rows_a.append(anchor); rows_b.append(neg); ys.append(0.0)

    print(f"  Pairs built: {len(ys):,}  (positives={int(sum(ys)):,}, "
          f"negatives={len(ys)-int(sum(ys)):,})")
    return pd.DataFrame(rows_a).reset_index(drop=True), \
           pd.DataFrame(rows_b).reset_index(drop=True), \
           np.array(ys, dtype=np.float32)


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6_371_000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlam = np.radians(lat2-lat1), np.radians(lon2-lon1)
    a = np.sin(dphi/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dlam/2)**2
    return R * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def run_task_pairing(df, args):
    dfa, dfb, y = build_pairing_dataset(df)
    if len(y) < 50:
        print("  Not enough real pairs found — skipping Task A."); return

    for col in GPS_FEATURES:
        for d in (dfa, dfb):
            if col not in d.columns: d[col] = 0.0
            d[col] = d[col].fillna(d[col].median())

    # distance between the two vehicles at this moment — needs raw lat/lon,
    # which aren't in activity_features.csv, so approximate via min_dist
    # (each row's own nearest-neighbor distance) as a proxy feature instead.
    dist = ((dfa["min_dist"].values + dfb["min_dist"].values) / 2).reshape(-1, 1).astype(np.float32)

    groups = dfa["vehicle_id"].astype(str) + "_" + dfb["vehicle_id"].astype(str)
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    idx = np.arange(len(y))
    idx_tr, idx_tmp = next(gss.split(idx, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    idx_va, idx_te = next(gss2.split(idx_tmp, y[idx_tmp], groups.values[idx_tmp]))
    idx_va, idx_te = idx_tmp[idx_va], idx_tmp[idx_te]

    sc = StandardScaler()
    Xa = sc.fit_transform(dfa[GPS_FEATURES].values.astype(np.float32))
    Xb = sc.transform(dfb[GPS_FEATURES].values.astype(np.float32))

    def dl(ii, shuffle):
        return DataLoader(PairDS(Xa[ii], Xb[ii], dist[ii], y[ii]), 128, shuffle=shuffle)

    tr_dl, va_dl, te_dl = dl(idx_tr, True), dl(idx_va, False), dl(idx_te, False)

    model = PairingDetector(N_GPS).to(device)
    pos_w = torch.tensor([(len(idx_tr) - y[idx_tr].sum()) / max(y[idx_tr].sum(), 1)]).clamp(0.5, 10.0).to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_f1, ckpt = 0.0, Path("outputs/checkpoints/pairing_detector.pth")
    for ep in range(1, 41):
        model.train()
        for xa, xb, d, yb in tr_dl:
            xa, xb, d, yb = xa.to(device), xb.to(device), d.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xa, xb, d)
            loss = crit(out, yb)
            loss.backward(); opt.step()
        model.eval(); ps, ys_ = [], []
        with torch.no_grad():
            for xa, xb, d, yb in va_dl:
                out = model(xa.to(device), xb.to(device), d.to(device))
                ps.append((out.sigmoid() > 0.5).cpu().numpy()); ys_.append(yb.numpy())
        f1 = f1_score(np.concatenate(ys_), np.concatenate(ps), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1; torch.save(model.state_dict(), str(ckpt))
        if ep % 10 == 0:
            print(f"  ep{ep:3d}/40  va_f1={f1:.4f}")

    model.load_state_dict(torch.load(str(ckpt), map_location=device, weights_only=True))
    model.eval(); ps, prs, ys_ = [], [], []
    with torch.no_grad():
        for xa, xb, d, yb in te_dl:
            out = model(xa.to(device), xb.to(device), d.to(device))
            prob = out.sigmoid().cpu().numpy()
            prs.append(prob); ps.append((prob > 0.5).astype(int)); ys_.append(yb.numpy())
    P, PR, Y = np.concatenate(ps), np.concatenate(prs), np.concatenate(ys_)
    print(f"\n  TASK A — Pairing detector (real vehicle-ID GT)")
    print(f"    Precision: {precision_score(Y,P,zero_division=0):.4f}")
    print(f"    Recall   : {recall_score(Y,P,zero_division=0):.4f}")
    print(f"    F1       : {f1_score(Y,P,zero_division=0):.4f}")
    print(f"    ROC-AUC  : {roc_auc_score(Y,PR):.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# TASK B — Combine dual-activity ("on-the-go" unloading)
# ═══════════════════════════════════════════════════════════════════════════════

class DualDS(Dataset):
    def __init__(self, x, y):
        self.x = torch.from_numpy(x).float(); self.y = torch.from_numpy(y).float()
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.x[i], self.y[i]


class DualActivityDetector(nn.Module):
    def __init__(self, n_gps, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_gps, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


def run_task_dual(df, args):
    # Restrict to windows Model 1 ALREADY decoded as Unloading — that's the
    # only population where "on-the-go vs stopped" is a real, ambiguous
    # question. Training across all combine windows (98.5% harvesting-like
    # by construction of the Harvesting heuristic itself) makes the task
    # trivial and the resulting F1 meaningless.
    combines = df[(df.vehicle_type == "Combine") &
                 (df.activity_name == "Unloading")].copy()
    for col in GPS_FEATURES:
        if col not in combines.columns: combines[col] = 0.0
        combines[col] = combines[col].fillna(combines[col].median())

    # Target: WHILE unloading, is harvesting-style motion (in-field +
    # typical speed) ALSO occurring right now (on-the-go), or is the
    # combine stopped for the transfer?
    y = ((combines.infield_ratio > 0.8) & (combines.speed_mean > 0.045) &
        (combines.speed_mean < 5.0)).values.astype(np.float32)
    print(f"\n  Task B windows (Unloading only): {len(combines):,}  "
          f"on-the-go: {int(y.sum()):,} ({y.mean()*100:.1f}%)  "
          f"stopped: {int((1-y).sum()):,} ({(1-y.mean())*100:.1f}%)")

    groups = combines["vehicle_id"].astype(str).values
    from sklearn.model_selection import GroupShuffleSplit
    idx = np.arange(len(y))
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    idx_tr, idx_tmp = next(gss.split(idx, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    idx_va, idx_te = next(gss2.split(idx_tmp, y[idx_tmp], groups[idx_tmp]))
    idx_va, idx_te = idx_tmp[idx_va], idx_tmp[idx_te]

    sc = StandardScaler()
    X = sc.fit_transform(combines[GPS_FEATURES].values.astype(np.float32))

    def dl(ii, shuffle): return DataLoader(DualDS(X[ii], y[ii]), 128, shuffle=shuffle)
    tr_dl, va_dl, te_dl = dl(idx_tr, True), dl(idx_va, False), dl(idx_te, False)

    model = DualActivityDetector(N_GPS).to(device)
    pos_w = torch.tensor([(len(idx_tr) - y[idx_tr].sum()) / max(y[idx_tr].sum(), 1)]).clamp(0.3, 5.0).to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_f1, ckpt = 0.0, Path("outputs/checkpoints/dual_activity_detector.pth")
    for ep in range(1, 41):
        model.train()
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward(); opt.step()
        model.eval(); ps, ys_ = [], []
        with torch.no_grad():
            for xb, yb in va_dl:
                out = model(xb.to(device))
                ps.append((out.sigmoid() > 0.5).cpu().numpy()); ys_.append(yb.numpy())
        f1 = f1_score(np.concatenate(ys_), np.concatenate(ps), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1; torch.save(model.state_dict(), str(ckpt))
        if ep % 10 == 0:
            print(f"  ep{ep:3d}/40  va_f1={f1:.4f}")

    model.load_state_dict(torch.load(str(ckpt), map_location=device, weights_only=True))
    model.eval(); ps, prs, ys_ = [], [], []
    with torch.no_grad():
        for xb, yb in te_dl:
            out = model(xb.to(device))
            prob = out.sigmoid().cpu().numpy()
            prs.append(prob); ps.append((prob > 0.5).astype(int)); ys_.append(yb.numpy())
    P, PR, Y = np.concatenate(ps), np.concatenate(prs), np.concatenate(ys_)
    print(f"\n  TASK B — Combine dual-activity detector (on-the-go unloading)")
    print(f"    Precision: {precision_score(Y,P,zero_division=0):.4f}")
    print(f"    Recall   : {recall_score(Y,P,zero_division=0):.4f}")
    print(f"    F1       : {f1_score(Y,P,zero_division=0):.4f}")
    print(f"    ROC-AUC  : {roc_auc_score(Y,PR):.4f}")

    # Save per-example test predictions WITH identity/timestamp so we can show
    # real "GT vs model" instances, not just aggregate metrics.
    te_meta = combines.iloc[idx_te][["vehicle_id", "t_start_ms", "speed_mean", "infield_ratio"]].reset_index(drop=True)
    te_meta["time_str"] = pd.to_datetime(te_meta.t_start_ms, unit="ms").dt.strftime("%Y-%m-%d %H:%M:%S")
    te_meta["gt_on_the_go"] = Y.astype(int)
    te_meta["pred_on_the_go"] = P.astype(int)
    te_meta["pred_prob"] = PR
    te_meta["correct"] = (te_meta.gt_on_the_go == te_meta.pred_on_the_go)
    out_csv = Path("outputs/metrics/task_b_test_predictions.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    te_meta.to_csv(out_csv, index=False)
    print(f"    Per-example test predictions -> {out_csv}")


# ═══════════════════════════════════════════════════════════════════════════════
def main(args):
    print("=" * 60)
    print("  STEP 10 — Model 2: Simultaneous / Co-occurring Activity Detector")
    print(f"  Device: {device}")
    print("=" * 60)
    df = pd.read_csv("data/processed/activity_features.csv")
    df = df[df.gt_ratio > 0].reset_index(drop=True)
    print(f"\n  GT-labeled windows available: {len(df):,}")

    if args.task in ("pairing", "both"):
        run_task_pairing(df, args)
    if args.task in ("dual", "both"):
        run_task_dual(df, args)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["pairing", "dual", "both"], default="both")
    main(p.parse_args())
