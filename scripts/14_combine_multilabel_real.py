#!/usr/bin/env python3
"""
Combine multi-label: Harvesting + Unloading, with an explicit honesty split
between labels that come from observed records and labels that are derived.

LABEL PROVENANCE
  Unloading  : REAL. Taken from the decoded vehicle-ID transfer records
               (df_full.partner_giving_to). A window is positive if any GPS
               second inside it carries a giving-link.
  Harvesting : DERIVED. There is no recorded harvesting state anywhere in the
               archive; every "Harvesting" label in the project satisfies
               `infield==1 AND 0.045 <= speed <= 5` (verified: 249,491/249,491,
               zero exceptions). It is therefore a threshold indicator, not an
               observation.

WHY THE FEATURE ARMS MATTER
  Because Harvesting IS that threshold, handing the model speed_mean /
  infield_ratio / spd_bins / dist_total_m makes predicting it circular: the
  inputs contain the label's definition. The `noleak` arm removes exactly
  those columns, so the Harvesting head has to infer the state from turning
  behaviour, geometry, neighbours and imagery instead. Unloading is a real
  label, so nothing needs removing for it -- proximity is legitimate evidence,
  not leakage.

REPORTING
  Accuracy is deliberately printed next to the always-negative rate, because
  both labels are imbalanced and accuracy alone is dominated by prevalence.
  ROC-AUC / PR-AUC / F1 are the metrics that carry information here.

Splits: 5-fold GroupKFold on vehicle_id -- no combine appears in train and
test. Model: HistGradientBoosting (small data, no GPU needed).

Usage:
  python scripts/14_combine_multilabel_real.py
Output:
  outputs/metrics/combine_multilabel_real.json
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             accuracy_score, precision_score, recall_score)

Path("outputs/metrics").mkdir(parents=True, exist_ok=True)

# ── features that encode the Harvesting threshold itself ─────────────────────
SPEED_LEAK = (["speed_mean", "speed_std", "speed_max", "speed_min",
               "idle_ratio", "dist_total_m"] +
              [f"spd_bin_{i}" for i in range(8)])
INFIELD_LEAK = ["infield_ratio"]
LEAK = SPEED_LEAK + INFIELD_LEAK

DROP_ALWAYS = ["file_idx", "vehicle_id", "vehicle_type", "t_start_ms", "t_end_ms",
               "activity_label", "activity_name", "gt_ratio", "is_gt_window",
               "partner_receiving_from", "partner_giving_to"]


def build():
    f = pd.read_csv("data/processed/activity_features.csv")
    f = f[f.vehicle_type == "Combine"].reset_index(drop=True)

    raw = pd.read_pickle("data/processed/df_full.pkl")
    raw = raw[raw.vehicle_type == "Combine"]
    raw = raw[["file_idx", "gps_time_ms", "partner_giving_to", "infield", "speed_ms"]]

    # ── REAL unloading label: any giving-link second inside the window ──────
    give = raw[raw.partner_giving_to.notna()]
    keys = set()
    for fi, t in zip(give.file_idx.values, give.gps_time_ms.values):
        keys.add((fi, int(t // 30000)))
    w = (f.t_start_ms // 30000).astype("int64")
    # a 60s window covers two 30s buckets
    y_unload = np.array([((fi, b) in keys) or ((fi, b + 1) in keys)
                         for fi, b in zip(f.file_idx.values, w.values)],
                        dtype=int)

    # ── DERIVED harvesting label: the project's own threshold indicator ─────
    y_harvest = ((f.infield_ratio > 0.5) &
                 (f.speed_mean >= 0.045) &
                 (f.speed_mean <= 5.0)).values.astype(int)

    # ── image features, joined on (file_idx, t_start_ms) ────────────────────
    man = pd.read_csv("data/images/labels.csv")
    imf = np.load("data/processed/img_features.npy")
    man = man.reset_index().rename(columns={"index": "_row"})
    key = f[["file_idx", "t_start_ms"]].merge(
        man[["file_idx", "t_start_ms", "_row"]], on=["file_idx", "t_start_ms"], how="left")
    has_img = key._row.notna().values
    img = np.full((len(f), imf.shape[1]), np.nan, dtype=np.float32)
    img[has_img] = imf[key._row[has_img].astype(int).values]

    gps_cols = [c for c in f.columns if c not in DROP_ALWAYS]
    return f, gps_cols, y_harvest, y_unload, img, has_img


def evaluate(X, y, groups, name, label, out):
    """5-fold grouped CV for one (feature set, label) pair."""
    rows = {k: [] for k in ["roc", "pr", "f1", "acc", "prec", "rec"]}
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        if y[tr].sum() == 0 or y[te].sum() == 0:
            continue
        m = HistGradientBoostingClassifier(max_iter=300, random_state=0)
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        pred = (p >= 0.5).astype(int)
        rows["roc"].append(roc_auc_score(y[te], p))
        rows["pr"].append(average_precision_score(y[te], p))
        rows["f1"].append(f1_score(y[te], pred, zero_division=0))
        rows["acc"].append(accuracy_score(y[te], pred))
        rows["prec"].append(precision_score(y[te], pred, zero_division=0))
        rows["rec"].append(recall_score(y[te], pred, zero_division=0))
    prev = y.mean()
    res = {k: (float(np.mean(v)), float(np.std(v))) for k, v in rows.items() if v}
    res["prevalence"] = float(prev)
    res["always_negative_acc"] = float(1 - prev)
    out[f"{label}__{name}"] = res
    r = res
    print(f"    {name:22s} ROC {r['roc'][0]:.3f}±{r['roc'][1]:.3f}   "
          f"PR {r['pr'][0]:.3f}   F1 {r['f1'][0]:.3f}   "
          f"acc {r['acc'][0]:.3f}  (always-neg {1-prev:.3f})")
    return res


def main():
    f, gps_cols, y_h, y_u, img, has_img = build()
    groups = f.vehicle_id.values
    noleak_cols = [c for c in gps_cols if c not in LEAK]

    print("=" * 78)
    print("  Combine multi-label — Harvesting (derived) + Unloading (REAL records)")
    print("=" * 78)
    print(f"  windows: {len(f):,}   combines: {f.vehicle_id.nunique()}")
    print(f"  Unloading  prevalence: {y_u.mean()*100:5.2f}%   (REAL transfer records)")
    print(f"  Harvesting prevalence: {y_h.mean()*100:5.2f}%   (threshold indicator)")
    print(f"  windows with a matching image: {has_img.sum():,} / {len(f):,}")

    Xfull = f[gps_cols].fillna(0).values.astype(np.float32)
    Xnl = f[noleak_cols].fillna(0).values.astype(np.float32)
    out = {}

    print(f"\n  UNLOADING  (real label — proximity is evidence, not leakage)")
    evaluate(Xfull, y_u, groups, "gps_full", "unloading", out)
    evaluate(Xnl, y_u, groups, "gps_noleak", "unloading", out)

    print(f"\n  HARVESTING (derived label — 'gps_full' is circular by construction)")
    evaluate(Xfull, y_h, groups, "gps_full", "harvesting", out)
    evaluate(Xnl, y_h, groups, "gps_noleak", "harvesting", out)

    # image arms, restricted to windows that actually have an image
    if has_img.sum() > 500:
        gi, gu, gh = groups[has_img], y_u[has_img], y_h[has_img]
        Xi = img[has_img]
        Xni = np.hstack([Xnl[has_img], Xi])
        print(f"\n  IMAGE ARMS  (n={has_img.sum():,} windows with imagery)")
        evaluate(Xi, gu, gi, "img_only", "unloading", out)
        evaluate(Xni, gu, gi, "noleak+img", "unloading", out)
        evaluate(Xi, gh, gi, "img_only", "harvesting", out)
        evaluate(Xni, gh, gi, "noleak+img", "harvesting", out)

    with open("outputs/metrics/combine_multilabel_real.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print("\n  → outputs/metrics/combine_multilabel_real.json")


if __name__ == "__main__":
    main()
