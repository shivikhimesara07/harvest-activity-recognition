#!/usr/bin/env python3
"""
STEP 13 — Silver-standard agreement study on UNLABELED 2018 data.

2018 has no human ground truth, but the rule-based activity method (validated
at ~96.5% against 2014 human labels in the professor's paper) can be applied
to raw GPS. This script runs BOTH the rules and the trained deep model on the
same 2018 windows and reports how often they AGREE.

What this is:   agreement with a validated reference method (silver standard).
What this is NOT: an accuracy claim — when model and rules disagree, either
                  could be right. Report it as "X% agreement with the
                  rule-based reference on unseen 2018 data".

Known limitations (printed in the summary too):
  * The 2018 harvesting rule cannot check in-field status (no field polygons
    for 2018), so it is speed-band-only: combine at 0.5-4.5 m/s. A combine
    creeping on a road would be rule-labeled Harvesting.
  * Proximity rules approximate "partner within 15 m" via min_dist +
    n_*_nearby features.
  * Model 1's 2014 training labels partially used similar heuristics for
    harvesting, so agreement is not fully independent evidence. Disclose.

Usage (on the GPU server, after copying the 2018 data folder there):
  python scripts/13_rule_agreement_2018.py \
      --data_root data_2018/Harvest_Ballet_2018 \
      --arch Image+GPS_Concat --max_days 3
"""
import sys, json, argparse, glob, importlib.util, re
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix

from src.data.feature_engineering import FEATURE_COLS, extract_window_features
from src.utils.gpu_utils import get_device, set_seeds

set_seeds(42)
device = get_device()

SCRIPTS = Path(__file__).parent

def _load_module(fname, name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / fname)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# Reuse the exact model classes / feature config from training, and the
# GPS txt parser + satellite renderer from the qualitative 2018 script.
m08 = _load_module("08_train_multiarch.py", "m08")
m11 = _load_module("11_test_on_2018.py",   "m11")

GPS_FEATURES = m08.GPS_FEATURES
N_GPS        = m08.N_GPS
IMG_FEAT_DIM = m08.IMG_FEAT_DIM
ARCH_REGISTRY = m08.ARCH_REGISTRY
ACT_NAMES    = ["Harvesting", "Loading", "Idle"]

WINDOW_MS, STRIDE_MS = 60_000, 30_000
ML_GT_FRAC = 0.10

# Professor-style rule thresholds
HARV_SPEED_LO, HARV_SPEED_HI = 0.5, 4.5
IDLE_SPEED  = 0.1
CLOSE_M     = 15.0

OUT_DIR = Path("outputs/test_2018")
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR = OUT_DIR / "agreement_images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 2018 FILE DISCOVERY — pick the days with the most vehicles logging at once
# ═══════════════════════════════════════════════════════════════════════════════

def discover_files(root: Path):
    """Return {date: {vehicle_key: [paths]}} for all gps_*.txt under root.
    vehicle_key = (vehicle_type, unit_id), type from the parent folder name."""
    by_date = defaultdict(lambda: defaultdict(list))
    for p in root.rglob("gps_*.txt"):
        m = re.match(r"gps_(\d{4})_(\d{2})_(\d{2})_", p.name)
        if not m:
            continue
        date = "-".join(m.groups())
        folder_chain = "/".join(part.lower() for part in p.parts)
        if "combine" in folder_chain:
            vtype = "Combine"
        elif "kart" in folder_chain:
            vtype = "Grain Kart"
        elif "truck" in folder_chain:
            vtype = "Truck"
        else:
            continue
        unit = p.parent.name  # e.g. "p_e 7130"
        by_date[date][(vtype, unit)].append(p)
    return by_date


# ═══════════════════════════════════════════════════════════════════════════════
# RULE-BASED WINDOW LABELS (silver standard)
# ═══════════════════════════════════════════════════════════════════════════════

def rule_label(row) -> int:
    """One label per window from the validated rule set.
    Returns 0=Harvesting, 1=Loading, 2=Idle, -1=neither (road travel etc.).
    Vehicle-consistent, same as the 2014 GT structure: combines never Load,
    karts/trucks never Harvest."""
    speed   = row["speed_mean"]
    idle_r  = row.get("idle_ratio", 0.0)
    close   = row.get("min_dist", 9999.0) <= CLOSE_M
    if row.get("is_combine", 0) == 1:
        if HARV_SPEED_LO <= speed <= HARV_SPEED_HI:
            return 0
        if speed < IDLE_SPEED or idle_r > 0.8:
            return 2
        return -1
    if row.get("is_kart", 0) == 1:
        if close and row.get("n_combine_nearby", 0) >= 1:
            return 1
        if speed < IDLE_SPEED or idle_r > 0.8:
            return 2
        return -1
    # Truck
    if close and row.get("n_kart_nearby", 0) >= 1:
        return 1
    if speed < IDLE_SPEED or idle_r > 0.8:
        return 2
    return -1


def make_ml_label(votes) -> np.ndarray:
    """Same >=10%-of-valid-windows aggregation used for 2014 training labels."""
    counts = np.zeros(3, np.float32); valid = 0
    for v in votes:
        if v >= 0:
            counts[v] += 1; valid += 1
    if valid == 0:
        return None
    return (counts / valid >= ML_GT_FRAC).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main(args):
    print("=" * 70)
    print("  STEP 13 — Model vs rule-based reference: agreement on 2018 data")
    print("  (silver-standard AGREEMENT, not accuracy — see docstring)")
    print("=" * 70)

    root = Path(args.data_root)
    if not root.exists():
        print(f"ERROR: {root} not found. Copy the Harvest_Ballet_2018 folder there.")
        sys.exit(1)

    by_date = discover_files(root)
    # Rank days: most distinct vehicles first (proximity rules need partners)
    ranked = sorted(by_date.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    days   = ranked[:args.max_days]
    print(f"\n  {len(by_date)} days found; using top {len(days)} by vehicle count:")
    for date, vehs in days:
        print(f"    {date}: {len(vehs)} vehicles — " +
              ", ".join(f"{t} {u}" for (t, u) in sorted(vehs)))

    # ── Parse GPS for the chosen days ─────────────────────────────────────────
    frames = []
    for date, vehs in days:
        for (vtype, unit), paths in vehs.items():
            vid = f"2018_{vtype.replace(' ', '')}_{unit.replace(' ', '')}"
            for p in sorted(paths):
                df = m11.parse_ckt_gps_txt(p, vid, vtype)
                df["date"] = date
                frames.append(df)
    df_all = pd.concat(frames, ignore_index=True)
    print(f"\n  Parsed {len(df_all):,} GPS points, "
          f"{df_all.vehicle_id.nunique()} vehicles, {len(days)} days")

    # ── Build windows per (vehicle, date) ─────────────────────────────────────
    print("\n  Building 60 s / 30 s windows with the training feature extractor...")
    win_rows = []
    for (vid, date), grp in df_all.groupby(["vehicle_id", "date"]):
        vtype = grp.vehicle_type.iloc[0]
        day_pts = df_all[df_all.date == date]
        t0, t1 = grp.gps_time_ms.min(), grp.gps_time_ms.max()
        starts = np.arange(t0, t1 - WINDOW_MS, STRIDE_MS)
        if len(starts) > args.max_windows_per_vehicle_day:
            starts = starts[:args.max_windows_per_vehicle_day]
        for ts in starts:
            te  = ts + WINDOW_MS
            sub = grp[(grp.gps_time_ms >= ts) & (grp.gps_time_ms < te)]
            if len(sub) < 5:
                continue
            ctx = day_pts[(day_pts.gps_time_ms >= ts) & (day_pts.gps_time_ms < te)]
            feat = extract_window_features(sub, ctx, vtype)
            feat.update(t_start_ms=ts, t_end_ms=te, vehicle_id=vid,
                        vehicle_type=vtype, date=date)
            win_rows.append(feat)
    df_win = pd.DataFrame(win_rows)
    print(f"  Windows built: {len(df_win):,}")
    if len(df_win) < args.seq_len:
        print("ERROR: not enough windows."); sys.exit(1)

    for col in GPS_FEATURES:
        if col not in df_win.columns: df_win[col] = 0.0
        df_win[col] = df_win[col].fillna(0.0)

    # ── Rule labels per window ────────────────────────────────────────────────
    df_win["rule_label"] = df_win.apply(rule_label, axis=1)
    n_valid = (df_win.rule_label >= 0).sum()
    print(f"  Rule-labeled windows: {n_valid:,} / {len(df_win):,} "
          f"({(df_win.rule_label < 0).sum():,} = road travel / neither, excluded from votes)")
    for k, nm in enumerate(ACT_NAMES):
        print(f"    {nm:<11}: {(df_win.rule_label == k).sum():,}")

    # ── Scaler from 2014 training distribution (same as script 11) ────────────
    df_tr = pd.read_csv("data/processed/activity_features.csv")
    mask = (
        ((df_tr.activity_name == "Harvesting") & (
            (df_tr.gt_ratio > 0) |
            ((df_tr.is_combine == 1) & (df_tr.infield_ratio > 0.8) &
             (df_tr.speed_mean > 0.045) & (df_tr.speed_mean < 5.0)))) |
        ((df_tr.activity_name.isin(["Loading", "Unloading"])) & (df_tr.gt_ratio > 0)) |
        ((df_tr.activity_name == "Idle") & (df_tr.gt_ratio > 0.3))
    )
    df_tr_use = df_tr[mask]
    for col in GPS_FEATURES:
        if col not in df_tr_use.columns: df_tr_use[col] = 0.0
    sc = StandardScaler().fit(df_tr_use[GPS_FEATURES].fillna(0.0).values.astype(np.float32))
    Xg = sc.transform(df_win[GPS_FEATURES].values.astype(np.float32))

    # ── Satellite images → frozen ResNet18 features ───────────────────────────
    print("\n  Checking satellite tile connectivity...")
    if not m11.check_connectivity():
        print("ERROR: no tile server reachable."); sys.exit(1)

    from torchvision import models, transforms
    from PIL import Image
    backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = torch.nn.Identity()
    backbone = backbone.to(device).eval()
    tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    print(f"  Rendering {len(df_win):,} images (cached tiles reused)...")
    Xi = np.zeros((len(df_win), IMG_FEAT_DIM), np.float32)
    df_win = df_win.reset_index(drop=True)
    for i, row in df_win.iterrows():
        ts, te, vid = row.t_start_ms, row.t_end_ms, row.vehicle_id
        pts = df_all[(df_all.vehicle_id == vid) &
                     (df_all.gps_time_ms >= ts) & (df_all.gps_time_ms < te)]
        others = []
        for ovid, ogrp in df_all[(df_all.date == row.date) &
                                 (df_all.vehicle_id != vid) &
                                 (df_all.gps_time_ms >= ts) &
                                 (df_all.gps_time_ms < te)].groupby("vehicle_id"):
            if len(ogrp) >= 2:
                others.append((ogrp.lat.tolist(), ogrp.lon.tolist(),
                               ogrp.vehicle_type.iloc[0]))
        out_png = IMG_DIR / f"{vid}_t{int(ts)}.png"
        try:
            if not out_png.exists():
                m11.render_window_2018(pts, others, row.vehicle_type, out_png)
            img = Image.open(str(out_png)).convert("RGB")
            with torch.no_grad():
                Xi[i] = backbone(tf(img).unsqueeze(0).to(device)).cpu().numpy()[0]
        except Exception as e:
            print(f"    window {i}: image failed ({e}) — zeros used")
        if (i + 1) % 200 == 0:
            print(f"    {i + 1:,}/{len(df_win):,}")

    # ── Sequences (seq_len consecutive windows, stride 6, no time gaps) ───────
    SL, SSTRIDE = args.seq_len, max(1, round(args.seq_len * 0.15))
    seqs = []   # (gps, img, rule_bits, vid, vtype, t0)
    for (vid, date), grp in df_win.groupby(["vehicle_id", "date"]):
        idxs = grp.index.values
        tarr = grp.t_start_ms.values
        run  = [idxs[0]]
        runs = []
        for a, b in zip(range(len(idxs) - 1), range(1, len(idxs))):
            if tarr[b] - tarr[a] == STRIDE_MS:
                run.append(idxs[b])
            else:
                runs.append(run); run = [idxs[b]]
        runs.append(run)
        for r in runs:
            r = np.array(r)
            for s in range(0, len(r) - SL + 1, SSTRIDE):
                wi   = r[s:s + SL]
                bits = make_ml_label(df_win.loc[wi, "rule_label"].values)
                if bits is None:
                    continue
                seqs.append((Xg[wi], Xi[wi], bits, vid,
                             df_win.loc[wi[0], "vehicle_type"],
                             df_win.loc[wi[0], "t_start_ms"]))
    print(f"\n  Sequences: {len(seqs):,} (seq_len={SL}, stride={SSTRIDE})")
    if not seqs:
        print("ERROR: no sequences survived."); sys.exit(1)

    # ── Load trained checkpoints (ensemble over all matching files) ───────────
    ckpt_glob = args.ckpt_glob or \
        f"outputs/checkpoints/multiarch/{args.arch.replace(' ', '_')}_fold*_s*.pth"
    paths = sorted(glob.glob(ckpt_glob)) or \
            sorted(glob.glob(f"outputs/checkpoints/multiarch/{args.arch.replace(' ', '_')}*.pth"))
    if not paths:
        print(f"ERROR: no checkpoints match {ckpt_glob}"); sys.exit(1)
    print(f"  Ensembling {len(paths)} checkpoints for {args.arch}")

    models_l = []
    for p in paths:
        net = ARCH_REGISTRY[args.arch](N_GPS).to(device)
        state = torch.load(p, map_location=device, weights_only=True)
        state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
        try:
            net.load_state_dict(state)
        except RuntimeError:
            net.load_state_dict(state, strict=False)
            print(f"    (loaded {Path(p).name} with strict=False)")
        net.eval(); models_l.append(net)

    # ── Predict + apply vehicle mask + threshold ──────────────────────────────
    G = torch.from_numpy(np.stack([s[0] for s in seqs])).float()
    I = torch.from_numpy(np.stack([s[1] for s in seqs])).float()
    probs = np.zeros((len(seqs), 3), np.float32)
    with torch.no_grad():
        for b in range(0, len(seqs), 128):
            gb, ib = G[b:b+128].to(device), I[b:b+128].to(device)
            for net in models_l:
                probs[b:b+128] += net(gb, ib).sigmoid().cpu().numpy()
    probs /= len(models_l)

    is_comb = np.array([s[4] == "Combine" for s in seqs])
    probs[~is_comb, 0] = 0.0   # karts/trucks never Harvesting
    probs[is_comb,  1] = 0.0   # combines never Loading
    P = (probs > args.thresh).astype(np.float32)
    R = np.stack([s[2] for s in seqs])

    # ── Agreement report ──────────────────────────────────────────────────────
    exact = accuracy_score(R, P)
    print(f"\n{'='*70}")
    print(f"  AGREEMENT — {args.arch} ensemble vs rule-based reference (2018)")
    print(f"{'='*70}")
    print(f"  Sequences compared    : {len(seqs):,}")
    print(f"  Exact-match agreement : {exact*100:.2f}%")
    print(f"  Per-label agreement   : {(1 - np.abs(P - R).mean())*100:.2f}%")
    per_class = {}
    for k, nm in enumerate(ACT_NAMES):
        acc   = accuracy_score(R[:, k], P[:, k])
        f1    = f1_score(R[:, k], P[:, k], zero_division=0)
        kappa = cohen_kappa_score(R[:, k], P[:, k]) if len(np.unique(R[:, k])) > 1 else float("nan")
        cm    = confusion_matrix(R[:, k], P[:, k], labels=[0, 1]).tolist()
        per_class[nm] = dict(agreement=acc, f1=f1, kappa=kappa, confusion=cm)
        print(f"    {nm:<11}: agree={acc*100:5.1f}%  F1={f1:.3f}  kappa={kappa:.3f}")
    for vt in ["Combine", "Grain Kart", "Truck"]:
        sel = np.array([s[4] == vt for s in seqs])
        if sel.sum():
            print(f"    [{vt:<10}] exact agreement: "
                  f"{accuracy_score(R[sel], P[sel])*100:5.1f}%  (n={int(sel.sum())})")

    # Disagreements → CSV for visual inspection against the saved images
    rows = []
    for i, (g, im, r, vid, vt, t0) in enumerate(seqs):
        if not np.array_equal(P[i], r):
            rows.append(dict(
                vehicle=vid, vtype=vt,
                time=str(pd.Timestamp(int(t0), unit="ms")),
                rule="+".join(n for n, b in zip(ACT_NAMES, r) if b),
                model="+".join(n for n, b in zip(ACT_NAMES, P[i]) if b) or "None",
                h_prob=float(probs[i, 0]), l_prob=float(probs[i, 1]),
                i_prob=float(probs[i, 2])))
    pd.DataFrame(rows).to_csv(OUT_DIR / "agreement_disagreements.csv", index=False)

    with open(OUT_DIR / "agreement_results.json", "w") as f:
        json.dump(dict(
            arch=args.arch, n_checkpoints=len(paths), n_sequences=len(seqs),
            exact_match_agreement=float(exact),
            per_label_agreement=float(1 - np.abs(P - R).mean()),
            per_class=per_class,
            caveats=[
                "Agreement with rule-based reference, NOT accuracy vs human GT.",
                "2018 harvesting rule is speed-band only (no in-field polygons).",
                "2014 training labels partially share these heuristics.",
            ]), f, indent=2)
    print(f"\n  Results → {OUT_DIR/'agreement_results.json'}")
    print(f"  Disagreements ({len(rows)}) → {OUT_DIR/'agreement_disagreements.csv'}")
    print(f"  Window images → {IMG_DIR}/")
    print("\n  REMINDER: report as agreement with the validated rule-based method,")
    print("  not as accuracy. Disagreements are inspectable via the saved images.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, default="data_2018/Harvest_Ballet_2018")
    p.add_argument("--arch",      type=str, default="Image+GPS_Concat")
    p.add_argument("--ckpt_glob", type=str, default="")
    p.add_argument("--max_days",  type=int, default=3,
                   help="Use the N days with the most vehicles logging")
    p.add_argument("--max_windows_per_vehicle_day", type=int, default=480,
                   help="Cap windows per vehicle-day (480 = 4 hours)")
    p.add_argument("--seq_len",   type=int, default=40,
                   help="Must match the trained checkpoints (40)")
    p.add_argument("--thresh",    type=float, default=0.5)
    main(p.parse_args())
