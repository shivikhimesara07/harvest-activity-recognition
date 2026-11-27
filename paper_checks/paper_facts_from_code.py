"""Facts for answering Prof. Zhang's comments on harvest_intel_paper_ASABE2026.docx, taken from the code and data
of the window-based pipeline in ~/Downloads/hi (scripts/08_train_multiarch.py) and the 2014 table of this project.

Reads only. Rebuilds the 1,677 sequences exactly as 08_train_multiarch.py does (same label filter, 40 windows per
sequence, a new sequence every round(40 * 0.15) = 6 windows, short tracks padded) and reports:
  - how much time each sequence really spans (the 1,200 s / 1,230 s question)
  - simple references on the same scored windows (always Harvesting; most common class per vehicle type)
  - the rule-based output (Zhang et al., 2017) converted to the same four window classes, scored on the same windows
  - unloading event counts, and the rule's in-field agreement with the manual in-field labels

Usage (laptop, from the harvest_ml folder):
  python3 paper/paper_facts_from_code.py ~/Downloads/hi/data/processed/activity_features.csv data/table_2014.parquet
"""
import sys, os
import numpy as np, pandas as pd

win_path, table_path = os.path.expanduser(sys.argv[1]), sys.argv[2]
SEQ, STEP = 40, max(1, round(40 * 0.15))
# position of each of the 50 hand-labelled tracks in the full 2014 list (same list as scripts/01_build_table.py)
IDX50 = [2,3,4,5,7,8,14,15,16,17,118,119,120,121,122,24,40,41,57,58,77,91,92,25,42,59,60,78,79,80,
         81,82,93,94,95,96,97,98,99,100,28,45,63,84,29,46,64,65,85,103]

w = pd.read_csv(win_path)
keep = (((w.activity_name == "Harvesting") & (w.is_combine == 1) & (w.infield_ratio > 0.8) & (w.speed_mean > 0.045) & (w.speed_mean < 5.0)) |
        ((w.activity_name == "Loading") & (w.gt_ratio > 0)) | ((w.activity_name == "Unloading") & (w.gt_ratio > 0)) |
        ((w.activity_name == "Idle") & (w.gt_ratio > 0.3)))                       # the mask in 08_train_multiarch.py
u = w[keep].reset_index(drop=True)
print(f"windows {len(w):,}, kept {len(u):,}: " + ", ".join(f"{k} {v:,}" for k, v in u.activity_name.value_counts().items()))

# ---- sequences, exactly as built in 08_train_multiarch.py
spans, sizes, pos = [], [], []
for _, g in u.groupby(["file_idx", "vehicle_id"]):
    idx = g.index.values
    starts = [0] if len(idx) < SEQ else range(0, len(idx) - SEQ + 1, STEP)
    for s in starts:
        wi = idx[s:s + SEQ]
        spans.append((u.t_end_ms[wi[-1]] - u.t_start_ms[wi[0]]) / 1000); sizes.append(len(wi)); pos.append(wi)
spans, sizes, pos = np.array(spans), np.array(sizes), np.concatenate(pos)
full = sizes == SEQ
print(f"\nsequences {len(spans):,}: {full.sum():,} with 40 windows, {(~full).sum()} shorter (padded; {sizes[~full].min()} to {sizes[~full].max()} windows)")
print(f"  span exactly 1,230 s: {(np.abs(spans[full] - 1230) < 1).sum():,}; longer: {(spans[full] > 1231).sum():,} "
      f"(90% of 40-window sequences span under {np.percentile(spans[full], 90) / 60:.0f} min)")
print(f"  scored window positions {len(pos):,} over {len(np.unique(pos)):,} distinct windows ({len(pos) / len(np.unique(pos)):.1f} times each); "
      f"kept windows never in a sequence: {len(u) - len(np.unique(pos))}")

lab = u.activity_name.values[pos]; vt = u.vehicle_type.values[pos]
print(f"\nreferences on the scored windows: always Harvesting {np.mean(lab == 'Harvesting'):.1%}; most common class per vehicle type "
      f"{sum(pd.Series(lab[vt == t]).value_counts().iloc[0] for t in np.unique(vt)) / len(lab):.1%}")

# ---- the rule-based output on the same windows
t = pd.read_parquet(table_path, columns=["track", "t_ms", "vehicle_type", "rule_harvest", "rule_unload", "rule_load",
                                          "harvest", "unload", "load", "infield", "infield_rule", "has_activity"])
by = {k: g for k, g in t.groupby("track")}
cls = lambda h, un, lo: np.where(un == 1, "Unloading", np.where(lo == 1, "Loading", np.where(h == 1, "Harvesting", "Idle")))
rule = np.empty(len(u), object)
for f, g in u.groupby("file_idx"):
    tr = by[IDX50[f - 1]]; ts = tr.t_ms.values
    rc = cls(tr.rule_harvest.values, tr.rule_unload.values, tr.rule_load.values)   # per second, Unloading > Loading > Harvesting > Idle
    for i, a, b in zip(g.index, g.t_start_ms.values, g.t_end_ms.values):
        lo, hi = np.searchsorted(ts, a), np.searchsorted(ts, b)
        v, n = np.unique(rc[lo:hi], return_counts=True); rule[i] = v[n.argmax()]      # majority class of the window's seconds
r = rule[pos]
print(f"rule-based output vs the window labels, same scored windows: {np.mean(r == lab):.1%} "
      f"({', '.join(f'{c} {np.mean(r[lab == c] == c):.1%}' for c in ['Harvesting', 'Loading', 'Unloading', 'Idle'])})")

# ---- unloading events
for name, v in [("combine", "Combine"), ("grain cart", "Grain Kart")]:
    n = 0
    for _, g in u[u.vehicle_type == v].groupby("file_idx"):
        m = (g.activity_name == "Unloading").values; tt = g.t_start_ms.values
        n += int((m & ~np.r_[False, m[:-1] & (np.diff(tt) <= 30000)]).sum())
    sec = 0
    for _, g in t[t.has_activity & (t.vehicle_type == name.split()[-1])].groupby("track"):
        m = g.unload.values == 1; sec += int((m & ~np.r_[False, m[:-1]]).sum())
    print(f"{name} unloading events: {n} as runs of kept windows, {sec} as runs of labelled seconds")

a = t[t.has_activity]
print(f"\nrule-based in-field output vs manual in-field labels, 50 labelled tracks: {np.mean(a.infield == a.infield_rule):.1%} of {len(a):,} readings")
print("labelled tracks by type:", a.groupby("vehicle_type", observed=True).track.nunique().to_dict())
