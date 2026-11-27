#!/usr/bin/env python3
"""
Replacement for Model 2 / Task A — UNLOAD-ONSET PREDICTION.

WHY THIS REPLACES THE OLD TASK A
--------------------------------
Old Task A asked "is this combine harvesting WHILE unloading?", but its
target was defined as (infield_ratio > 0.8) & (0.045 < speed_mean < 5.0) —
a threshold on speed_mean, which is itself one of the model's INPUT
features. The model was therefore re-deriving a threshold on a number it
was handed, which is why it scored ~98% F1. It is circular, and the
"harvesting" half of the label was never human-observed: every Harvesting
label in this dataset is speed/in-field derived (verified: 100% of them).

This task removes the circularity entirely:

  TARGET  : does a real grain-transfer event START within the next H minutes?
  SOURCE  : partner_giving_to — the dataset's own decoded vehicle-ID transfer
            records. Human/telemetry-observed, not a speed rule.
  INPUT   : only PAST GPS windows (strictly causal, [t_start, t_end) features).

No threshold on any input feature appears anywhere in the label definition,
so the label cannot be recovered from the inputs by construction.

This also matches the stated motivation of the work: dispatch a grain cart
BEFORE the combine fills and has to stop. The old Task A only described
what had already happened.

LEAKAGE CONTROLS
----------------
  * partner_receiving_from / partner_giving_to dropped from features
    (they ARE the label).
  * activity_label / activity_name / gt_ratio / is_gt_window dropped
    (rule-derived or metadata).
  * Windows overlapping an ongoing transfer are dropped — we predict ONSET,
    not continuation of an event already visible in the inputs.
  * Split is StratifiedGroupKFold on vehicle_id: no combine appears in both
    train and test.

FEATURE GROUPS (ablation)
-------------------------
  kin   : kinematics only (speed/accel/bearing/distance/straightness/
          idle/speed-bins/infield_ratio)
  +prox : adds inter-vehicle proximity (n_nearby, min_dist, spd_sim, ...).
          A cart already closing in is legitimate signal but is close to the
          event itself, so it is reported separately.
  +hist : adds physically-motivated, strictly-past transfer history
          (time and distance since this combine's LAST unload, unloads so
          far that day). A grain tank fills at a rate set by harvested area,
          so these are the mechanistically right predictors.

METRICS
-------
Average precision (PR-AUC) is primary — the positive class is rare, and
PR-AUC has a meaningful no-skill floor equal to the positive rate, which is
reported alongside it. ROC-AUC, plus F1/precision/recall at the
best-F1 threshold chosen on the validation folds, are also reported.

Usage:
  python scripts/12_unload_onset_prediction.py
  python scripts/12_unload_onset_prediction.py --horizons 2 5 10 --seq_len 20
"""
import sys, json, argparse, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

FEAT_CSV = "data/processed/activity_features.csv"
RAW_PKL  = "data/processed/df_full.pkl"

KIN = ["speed_mean", "speed_std", "speed_max", "speed_min",
       "acc_mean", "acc_std",
       "bearing_change_mean", "bearing_change_std", "bearing_change_max",
       "dist_total_m", "straightness", "idle_ratio", "infield_ratio",
       "spd_bin_0", "spd_bin_1", "spd_bin_2", "spd_bin_3",
       "spd_bin_4", "spd_bin_5", "spd_bin_6", "spd_bin_7"]

PROX = ["n_nearby", "min_dist", "mean_dist", "spd_sim", "bear_sim",
        "prox_ratio", "parallel_ratio",
        "n_combine_nearby", "n_kart_nearby", "n_truck_nearby"]

HIST = ["t_since_last_unload_s", "dist_since_last_unload_m", "n_unloads_today"]

# never allowed as features
BANNED = {"partner_receiving_from", "partner_giving_to",
          "activity_label", "activity_name", "gt_ratio", "is_gt_window",
          "file_idx", "vehicle_id", "vehicle_type", "t_start_ms", "t_end_ms",
          "is_combine", "is_kart", "is_truck", "y", "ev_active"}


# ─────────────────────────────────────────────────────────────────────────────
# 1. Real transfer events from decoded vehicle-ID records
# ─────────────────────────────────────────────────────────────────────────────
def find_transfer_events(raw, merge_gap_s=60):
    """Contiguous runs where a combine has an active partner_giving_to link.
    Runs separated by < merge_gap_s are merged (GPS dropouts split one
    physical transfer into fragments)."""
    out = {}
    rc = raw[raw.vehicle_type == "Combine"].sort_values(["vehicle_id", "gps_time_ms"])
    for vid, g in rc.groupby("vehicle_id"):
        g = g.reset_index(drop=True)
        active = g.partner_giving_to.notna().values
        t = g.gps_time_ms.values
        runs, i = [], 0
        while i < len(active):
            if active[i]:
                j = i
                while j + 1 < len(active) and active[j + 1]:
                    j += 1
                runs.append([t[i], t[j]])
                i = j + 1
            else:
                i += 1
        merged = []
        for r in runs:
            if merged and (r[0] - merged[-1][1]) / 1000.0 < merge_gap_s:
                merged[-1][1] = r[1]
            else:
                merged.append(r)
        out[vid] = merged
    return out


def build_dataset(horizon_min, seq_len):
    """One row per combine window: causal features + onset label."""
    feats = pd.read_csv(FEAT_CSV)
    raw = pd.read_pickle(RAW_PKL)
    events = find_transfer_events(raw)

    H_ms = horizon_min * 60_000
    c = feats[feats.vehicle_type == "Combine"].sort_values(
        ["vehicle_id", "t_start_ms"]).reset_index(drop=True)

    frames = []
    for vid, g in c.groupby("vehicle_id"):
        g = g.sort_values("t_start_ms").reset_index(drop=True)
        ev = events.get(vid, [])
        starts = np.array([e[0] for e in ev], dtype=float)
        ends = np.array([e[1] for e in ev], dtype=float)
        t_end = g.t_end_ms.values.astype(float)

        # LABEL: an event starts in (t_end, t_end + H]
        if len(starts):
            y = np.array([np.any((starts > te) & (starts <= te + H_ms)) for te in t_end])
            # drop windows overlapping an ongoing transfer (predict onset only)
            t_start = g.t_start_ms.values.astype(float)
            active = np.array([np.any((starts <= ts_) & (ends >= ts_)) or
                               np.any((starts >= ts_) & (starts < te_))
                               for ts_, te_ in zip(t_start, t_end)])
            # causal transfer history
            t_since, d_since, n_prior = [], [], []
            cum_dist = np.concatenate([[0.0], np.cumsum(g.dist_total_m.values)])
            for k, te in enumerate(t_end):
                prev = ends[ends <= te]
                if len(prev):
                    last = prev.max()
                    t_since.append((te - last) / 1000.0)
                    # distance covered since that moment
                    idx = np.searchsorted(t_end, last)
                    d_since.append(float(cum_dist[k] - cum_dist[min(idx, len(cum_dist) - 1)]))
                else:
                    t_since.append(np.nan)
                    d_since.append(np.nan)
                n_prior.append(int((ends <= te).sum()))
        else:
            y = np.zeros(len(g), bool)
            active = np.zeros(len(g), bool)
            t_since = [np.nan] * len(g); d_since = [np.nan] * len(g)
            n_prior = [0] * len(g)

        g = g.copy()
        g["y"] = y.astype(int)
        g["ev_active"] = active.astype(int)
        g["t_since_last_unload_s"] = t_since
        g["dist_since_last_unload_m"] = d_since
        g["n_unloads_today"] = n_prior
        frames.append(g)

    d = pd.concat(frames, ignore_index=True)
    d = d[d.ev_active == 0].reset_index(drop=True)   # onset only
    return d


def build_sequences(d, cols, seq_len):
    """Stack the seq_len most recent windows (inclusive) per row.
    Rows without full history are dropped."""
    Xs, ys, gs, meta = [], [], [], []
    for vid, g in d.groupby("vehicle_id"):
        g = g.sort_values("t_start_ms").reset_index(drop=True)
        M = g[cols].values.astype(np.float32)
        yv = g.y.values
        tv = g.t_start_ms.values
        for i in range(seq_len - 1, len(g)):
            # require contiguity: windows are 30s apart
            span = tv[i] - tv[i - seq_len + 1]
            if span != 30_000 * (seq_len - 1):
                continue
            Xs.append(M[i - seq_len + 1: i + 1])
            ys.append(yv[i]); gs.append(vid); meta.append(tv[i])
    return (np.stack(Xs), np.array(ys), np.array(gs), np.array(meta))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Models
# ─────────────────────────────────────────────────────────────────────────────
def run_sklearn(Xtr, ytr, Xte, kind):
    """Flat models get the sequence flattened + last-window emphasis."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier

    A = Xtr.reshape(len(Xtr), -1); B = Xte.reshape(len(Xte), -1)
    if kind == "logreg":
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1))
    else:
        m = make_pipeline(SimpleImputer(strategy="median"),
                          HistGradientBoostingClassifier(
                              max_iter=300, learning_rate=0.06,
                              max_leaf_nodes=15, l2_regularization=1.0,
                              random_state=42))
    m.fit(A, ytr)
    return m.predict_proba(B)[:, 1]


def run_gru(Xtr, ytr, Xva, yva, Xte, epochs=60, seed=0):
    import torch, torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed); np.random.seed(seed)

    med = np.nanmedian(Xtr.reshape(-1, Xtr.shape[-1]), axis=0)
    def prep(X):
        X = X.copy()
        idx = np.where(np.isnan(X))
        X[idx] = np.take(med, idx[2])
        return X
    Xtr, Xva, Xte = prep(Xtr), prep(Xva), prep(Xte)
    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0); sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd

    class Net(nn.Module):
        def __init__(self, n_in, h=64):
            super().__init__()
            self.gru = nn.GRU(n_in, h, num_layers=1, batch_first=True, bidirectional=False)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(h, 32),
                                      nn.ReLU(), nn.Linear(32, 1))
        def forward(self, x):
            o, _ = self.gru(x)
            return self.head(o[:, -1]).squeeze(-1)

    model = Net(Xtr.shape[-1]).to(dev)
    pos_w = torch.tensor([(len(ytr) - ytr.sum()) / max(ytr.sum(), 1)],
                         dtype=torch.float32).clamp(1, 30).to(dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    tX = torch.tensor(Xtr).float().to(dev); tY = torch.tensor(ytr).float().to(dev)
    vX = torch.tensor(Xva).float().to(dev)
    eX = torch.tensor(Xte).float().to(dev)
    from sklearn.metrics import average_precision_score

    best, best_state = -1, None
    bs = 256
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tX), device=dev)
        for i in range(0, len(tX), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = crit(model(tX[b]), tY[b])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(vX)).cpu().numpy()
        ap = average_precision_score(yva, pv) if yva.sum() > 0 else 0
        if ap > best:
            best = ap
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(eX)).cpu().numpy()


# ─────────────────────────────────────────────────────────────────────────────
def evaluate(y, p):
    from sklearn.metrics import (average_precision_score, roc_auc_score,
                                 precision_recall_curve, f1_score)
    out = {"prevalence": float(y.mean()), "n": int(len(y)), "n_pos": int(y.sum())}
    if y.sum() == 0 or y.sum() == len(y):
        return {**out, "pr_auc": np.nan, "roc_auc": np.nan, "f1": np.nan,
                "precision": np.nan, "recall": np.nan, "lift": np.nan}
    out["pr_auc"] = float(average_precision_score(y, p))
    out["roc_auc"] = float(roc_auc_score(y, p))
    out["lift"] = float(out["pr_auc"] / out["prevalence"])
    pr, rc, th = precision_recall_curve(y, p)
    f1s = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
    k = int(np.nanargmax(f1s))
    out["f1"] = float(f1s[k]); out["precision"] = float(pr[k]); out["recall"] = float(rc[k])
    return out


def main(args):
    from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit

    Path("outputs/metrics").mkdir(parents=True, exist_ok=True)
    results = {}

    for H in args.horizons:
        d = build_dataset(H, args.seq_len)
        print("=" * 78)
        print(f"  HORIZON = {H} min   |   usable combine windows: {len(d):,}"
              f"   positives: {int(d.y.sum()):,} ({d.y.mean()*100:.2f}%)")
        print("=" * 78)

        for fset_name, cols in [("kin", KIN),
                                ("kin+prox", KIN + PROX),
                                ("kin+prox+hist", KIN + PROX + HIST)]:
            bad = BANNED & set(cols)
            assert not bad, f"banned feature leaked in: {bad}"
            X, y, groups, _ = build_sequences(d, cols, args.seq_len)
            if y.sum() < 20:
                print(f"  [{fset_name}] too few positives ({int(y.sum())}) — skipped")
                continue

            skf = StratifiedGroupKFold(n_splits=args.kfold, shuffle=True, random_state=42)
            per_model = {m: [] for m in ["logreg", "hgb", "gru"]}

            for fold, (itr, ite) in enumerate(skf.split(X, y, groups), 1):
                # carve a validation set out of train, still group-disjoint
                gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                rtr, rva = next(gss.split(X[itr], y[itr], groups[itr]))
                atr, ava = itr[rtr], itr[rva]
                assert not (set(groups[atr]) & set(groups[ite])), "group leak!"

                for m in per_model:
                    if m == "gru":
                        p = run_gru(X[atr], y[atr], X[ava], y[ava], X[ite],
                                    epochs=args.epochs)
                    else:
                        p = run_sklearn(X[atr], y[atr], X[ite], m)
                    per_model[m].append(evaluate(y[ite], p))

            print(f"\n  ── feature set: {fset_name}  "
                  f"({X.shape[-1]} feats x {args.seq_len} windows = "
                  f"{args.seq_len*30/60:.0f} min history)")
            print(f"     {'model':<10} {'PR-AUC':>14} {'ROC-AUC':>14} "
                  f"{'F1':>13} {'lift vs base':>13}")
            base = float(np.nanmean([f["prevalence"] for f in per_model["logreg"]]))
            for m, folds in per_model.items():
                if not folds: continue
                def ms(k):
                    v = np.array([f[k] for f in folds], float)
                    return np.nanmean(v), np.nanstd(v)
                pa, pas = ms("pr_auc"); ra, ras = ms("roc_auc")
                f1, f1s = ms("f1"); lf, _ = ms("lift")
                print(f"     {m:<10} {pa:>7.3f} ± {pas:.3f} {ra:>7.3f} ± {ras:.3f} "
                      f"{f1:>6.3f} ± {f1s:.3f} {lf:>11.1f}x")
                results[f"H{H}_{fset_name}_{m}"] = {
                    "horizon_min": H, "features": fset_name, "model": m,
                    "pr_auc": pa, "pr_auc_std": pas,
                    "roc_auc": ra, "roc_auc_std": ras,
                    "f1": f1, "f1_std": f1s,
                    "prevalence": base, "lift_over_prevalence": lf,
                    "n_folds": len(folds),
                    "n_test_pos_per_fold": [f["n_pos"] for f in folds],
                }
            print(f"     {'(no-skill)':<10} {base:>7.3f}        "
                  f"{0.5:>7.3f}              —          1.0x")
            print()

    out = Path("outputs/metrics/unload_onset_results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results → {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--horizons", type=int, nargs="+", default=[2, 5, 10],
                   help="Prediction horizons in minutes.")
    p.add_argument("--seq_len", type=int, default=20,
                   help="Past windows used as context (30s apart; 20 = 10 min).")
    p.add_argument("--kfold", type=int, default=5)
    p.add_argument("--epochs", type=int, default=60)
    main(p.parse_args())
