"""Rebuilds the test predictions of the pairing model behind the paper's 96.1% (Model 2, pairing task), on the laptop.

The model was trained on 12 July 2026 by ~/Downloads/hi/scripts/10_train_simultaneous_detector.py (on frankie: folder
~/hi, conda env harvest_intel). That script saved the trained weights (outputs/checkpoints/pairing_detector.pth) but
not the per-pair test predictions. This script repeats its data steps exactly (same pairs, same random seeds, same
split, same scaling), loads the saved weights and writes every test pair with the model's answer. If the F1 it prints
is the paper's 96.1%, the rebuild is faithful.

Usage (laptop):
  python3 paper/pairing_test_predictions.py ~/Downloads/hi results/pairing_test_predictions.csv
"""
import sys, os
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

hi, out = os.path.expanduser(sys.argv[1]), sys.argv[2]
torch.manual_seed(42); np.random.seed(42)
FEATURE_COLS = ["speed_mean", "speed_std", "speed_max", "speed_min", "acc_mean", "acc_std",
                "bearing_change_mean", "bearing_change_std", "bearing_change_max", "dist_total_m", "straightness", "idle_ratio",
                "n_nearby", "min_dist", "mean_dist", "spd_sim", "bear_sim", "prox_ratio", "parallel_ratio",
                "n_combine_nearby", "n_kart_nearby", "n_truck_nearby", "infield_ratio", "is_combine", "is_kart", "is_truck",
                "spd_bin_0", "spd_bin_1", "spd_bin_2", "spd_bin_3", "spd_bin_4", "spd_bin_5", "spd_bin_6", "spd_bin_7"]   # src/data/feature_engineering.py
GPS = [c for c in FEATURE_COLS if c not in ("n_kart_nearby", "n_truck_nearby")]

df = pd.read_csv(hi + "/data/processed/activity_features.csv")
df = df[df.gt_ratio > 0].reset_index(drop=True)

# ---- build_pairing_dataset(), unchanged
rng = np.random.RandomState(42)
df["date"] = pd.to_datetime(df.t_start_ms, unit="ms").dt.date
by_file = {fid: g.reset_index(drop=True) for fid, g in df.groupby("file_idx")}
rows_a, rows_b, ys = [], [], []
for _, anchor in df[(df.partner_receiving_from >= 0) | (df.partner_giving_to >= 0)].iterrows():
    pid = anchor.partner_receiving_from if anchor.partner_receiving_from >= 0 else anchor.partner_giving_to
    if pid not in by_file: continue
    pg = by_file[pid]; j = (pg.t_start_ms - anchor.t_start_ms).abs().idxmin()
    rows_a.append(anchor); rows_b.append(pg.loc[j]); ys.append(1.0)
    same_day = df[(df.date == anchor.date) & (df.file_idx != anchor.file_idx) & (df.file_idx != pid)]
    if len(same_day):
        rows_a.append(anchor); rows_b.append(same_day.sample(1, random_state=rng.randint(2**31)).iloc[0]); ys.append(0.0)
dfa, dfb, y = pd.DataFrame(rows_a).reset_index(drop=True), pd.DataFrame(rows_b).reset_index(drop=True), np.array(ys, np.float32)
print(f"pairs {len(y):,} (positives {int(y.sum()):,})")

# ---- run_task_pairing(), up to training
for c in GPS:
    for d in (dfa, dfb):
        if c not in d.columns: d[c] = 0.0
        d[c] = d[c].fillna(d[c].median())
dist = ((dfa.min_dist.values + dfb.min_dist.values) / 2).reshape(-1, 1).astype(np.float32)
groups = dfa.vehicle_id.astype(str) + "_" + dfb.vehicle_id.astype(str)
idx = np.arange(len(y))
idx_tr, idx_tmp = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42).split(idx, y, groups))
idx_va, idx_te = next(GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42).split(idx_tmp, y[idx_tmp], groups.values[idx_tmp]))
idx_va, idx_te = idx_tmp[idx_va], idx_tmp[idx_te]
sc = StandardScaler(); Xa = sc.fit_transform(dfa[GPS].values.astype(np.float32)); Xb = sc.transform(dfb[GPS].values.astype(np.float32))

class PairingDetector(nn.Module):
    def __init__(self, n, hidden=128, dropout=0.3):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(hidden * 2 + 1, 64), nn.ReLU(), nn.Dropout(dropout * 0.5), nn.Linear(64, 1))
    def forward(self, a, b, d): return self.head(torch.cat([self.enc(a), self.enc(b), d], 1)).squeeze(-1)
m = PairingDetector(len(GPS)); m.load_state_dict(torch.load(hi + "/outputs/checkpoints/pairing_detector.pth", map_location="cpu", weights_only=True)); m.eval()
with torch.no_grad():
    prob = torch.sigmoid(m(torch.from_numpy(Xa[idx_te]), torch.from_numpy(Xb[idx_te]), torch.from_numpy(dist[idx_te]))).numpy()
Y, P = y[idx_te].astype(int), (prob > 0.5).astype(int)
print(f"test pairs {len(Y)} ({Y.sum()} true transfers, {len(Y) - Y.sum()} not) from {groups.values[idx_te].size and len(set(groups.values[idx_te]))} vehicle pairs")
print(f"F1 {f1_score(Y, P):.4f} | precision {precision_score(Y, P):.4f} | recall {recall_score(Y, P):.4f} | accuracy {accuracy_score(Y, P):.4f}")
t = lambda v: pd.to_datetime(v, unit="ms").dt.strftime("%Y-%m-%d %H:%M:%S")
res = pd.DataFrame({"vehicle_1": dfa.vehicle_id.values[idx_te], "vehicle_2": dfb.vehicle_id.values[idx_te],
                    "time_1": t(pd.Series(dfa.t_start_ms.values[idx_te])), "time_2": t(pd.Series(dfb.t_start_ms.values[idx_te])),
                    "true_transfer": Y, "predicted_transfer": P, "probability": prob.round(3), "correct": Y == P})
res.to_csv(out, index=False)
print(f"wrong: {int((~res.correct).sum())}  (missed transfers {int(((Y == 1) & (P == 0)).sum())}, false transfers {int(((Y == 0) & (P == 1)).sum())})")
print(res[~res.correct].to_string(index=False))
print("saved", out)
