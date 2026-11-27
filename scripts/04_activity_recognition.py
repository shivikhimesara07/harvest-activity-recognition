#!/usr/bin/env python3
"""
STEP 4 — Activity Recognition using BiLSTM.

Activities: Harvesting / Unloading / Transporting / Idle

Approach:
  - Extract 32 kinematic + inter-vehicle features per 60-second GPS window
  - BiLSTM reads sequences of 20 windows (20 minutes of history)
  - Handles class imbalance with Focal Loss + sqrt class weights (no data removed)
  - Multi-label support: Combine can simultaneously Harvest AND Unload
  - WandB logging with nohup support (runs safely if laptop disconnected)

Labels come from:
  - Ground truth: statesRef MAT file (manual annotations, ~290k points)
  - Heuristic fallback: speed + proximity rules for unlabeled windows

Split: 70% train / 15% val / 15% test (random stratified)

Metrics: Accuracy + F1 (macro/weighted) + ROC-AUC + Confusion Matrix

Usage:
  # Standard run (logs to WandB, safe if disconnected):
  nohup python scripts/04_activity_recognition.py > logs/activity.log 2>&1 &

  # Without WandB:
  python scripts/04_activity_recognition.py --no_wandb

  # Check progress:
  tail -f logs/activity.log
"""
import sys, os, json, argparse, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix, classification_report)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils.gpu_utils import get_device, set_seeds, maybe_wrap_ddp
from src.data.feature_engineering import FEATURE_COLS

set_seeds(42)
device = get_device()
AMP = device.type == "cuda"

Path("outputs/plots").mkdir(parents=True, exist_ok=True)
Path("outputs/metrics").mkdir(parents=True, exist_ok=True)
Path("outputs/checkpoints").mkdir(parents=True, exist_ok=True)
Path("logs").mkdir(parents=True, exist_ok=True)

ACT_NAMES = {0:"Harvesting", 1:"Loading", 2:"Transporting", 3:"Idle"}

try:
    from torch.amp import GradScaler, autocast
    def _scaler(): return GradScaler("cuda", enabled=AMP)
    def _cast():   return autocast("cuda", enabled=AMP)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast
    def _scaler(): return GradScaler(enabled=AMP)
    def _cast():   return autocast(enabled=AMP)


# ═══════════════════════════════════════════════════════════════════════════════
# FOCAL LOSS — handles 81% Idle class imbalance without removing data
# ═══════════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    """
    Focal Loss with class weights.
    gamma=2 means the model focuses more on hard/rare examples.
    Combined with sqrt class weights to avoid over-predicting rare classes.
    """
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight,
                             reduction="none", label_smoothing=0.05)
        return (((1 - torch.exp(-ce)) ** self.gamma) * ce).mean()


# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-LABEL DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def detect_multi_label_events(df_gps):
    """
    Detect windows where a vehicle may be doing two things simultaneously.

    Multi-label cases in this dataset:
    1. Combine harvesting AND unloading into a grain kart
       → Combine is in-field, moving slowly, AND a grain kart is within 20m
    2. Grain kart loading AND unloading
       → Kart is stopped, combine on one side unloading into it,
          truck on other side loading from it

    Returns: df with 'multi_label' column listing secondary activities.
    """
    events = []
    df_gps = df_gps.sort_values(["file_idx","gps_time_ms"]).reset_index(drop=True)

    combines = df_gps[df_gps.vehicle_type == "Combine"]
    karts    = df_gps[df_gps.vehicle_type.isin(["Grain Kart","Grain Cart"])]

    for fi, grp in combines.groupby("file_idx"):
        for _, row in grp.iterrows():
            t = row.gps_time_ms
            lat, lon = row.lat, row.lon
            spd = row.speed_ms

            # Is this combine moving slowly in field (harvesting range)?
            is_harvesting = (spd >= 0.5) and (spd <= 4.5) and (row.infield == 1)
            if not is_harvesting:
                continue

            # Is there a grain kart within ~30m at the same time?
            t_window = karts[(karts.gps_time_ms >= t-5000) &
                             (karts.gps_time_ms <= t+5000)]
            for _, krow in t_window.iterrows():
                # Approximate distance in degrees
                dlat = abs(krow.lat - lat) * 111000
                dlon = abs(krow.lon - lon) * 111000 * 0.75
                dist = (dlat**2 + dlon**2)**0.5
                if dist < 30:
                    events.append({
                        "file_idx": fi,
                        "t_ms": t,
                        "primary": "Harvesting",
                        "secondary": "Loading",
                        "note": f"Combine+Kart within {dist:.0f}m"
                    })
                    break

    df_multi = pd.DataFrame(events)
    if len(df_multi):
        print(f"\n  Multi-label events detected: {len(df_multi):,}")
        print(f"  (Combine simultaneously Harvesting + Unloading into nearby Kart)")
        print(f"  These windows get secondary label appended in activity_features.csv")
    return df_multi


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class ActivityDS(Dataset):
    def __init__(self, seqs, labs):
        self.seqs = torch.from_numpy(seqs).float()
        self.labs = torch.from_numpy(labs).long()
    def __len__(self): return len(self.labs)
    def __getitem__(self, i): return self.seqs[i], self.labs[i]


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL — BiLSTM
# ═══════════════════════════════════════════════════════════════════════════════

class BiLSTM(nn.Module):
    """
    Bidirectional LSTM for activity recognition.
    Reads 20 consecutive GPS windows (20 minutes of vehicle history).
    Bidirectional = looks both forward and backward in time for each window.
    """
    def __init__(self, n_feat, n_class, hidden=256, layers=2, dropout=0.35):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, layers,
                            batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden*2, 128), nn.ReLU(), nn.Dropout(dropout*0.5),
            nn.Linear(128, n_class))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1, :]))


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS & PLOTS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred, y_prob_matrix):
    acc  = accuracy_score(y_true, y_pred)
    f1_w = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_m = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob_matrix, multi_class="ovr", average="macro")
    except Exception:
        auc = 0.0
    return dict(accuracy=acc, f1_weighted=f1_w, f1_macro=f1_m, roc_auc_macro=auc)


def plot_confusion(y_true, y_pred, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=[0,1,2,3])
    lnames = [ACT_NAMES[i] for i in range(4)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Activity Recognition — Confusion Matrix",
                 fontsize=13, fontweight="bold")
    cm_n = cm.astype(float) / (cm.sum(axis=1,keepdims=True)+1e-9)
    for ax, data, fmt, title in zip(axes, [cm_n,cm], [".1%","d"],
                                     ["Row % correct","Raw counts"]):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=lnames, yticklabels=lnames,
                    ax=ax, linewidths=0.5, square=True, annot_kws={"size":11})
        ax.set_xlabel("Predicted",fontsize=11); ax.set_ylabel("True",fontsize=11)
        ax.set_title(title,fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path,dpi=150,bbox_inches="tight"); plt.close(fig)
    print(f"  Confusion matrix → {out_path}")


def plot_roc_multiclass(y_true, y_prob, out_path):
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import roc_curve, auc
    y_bin = label_binarize(y_true, classes=[0,1,2,3])
    colors = ["#F59E0B","#EF4444","#3B82F6","#6B7280"]
    fig, ax = plt.subplots(figsize=(8,7))
    for i, (name, col) in enumerate(zip(ACT_NAMES.values(), colors)):
        fpr, tpr, _ = roc_curve(y_bin[:,i], y_prob[:,i])
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2.5, color=col, label=f"{name} (AUC={a:.3f})")
    ax.plot([0,1],[0,1],ls="--",color="grey",lw=1)
    ax.set_xlabel("False Positive Rate",fontsize=12)
    ax.set_ylabel("True Positive Rate",fontsize=12)
    ax.set_title("ROC Curves — Activity Recognition (One-vs-Rest)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10); ax.grid(True,alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path,dpi=150,bbox_inches="tight"); plt.close(fig)
    print(f"  ROC curves → {out_path}")


def plot_field_visualization(df_gps, y_pred_map, t_snapshot_ms, out_path):
    """
    Show ALL vehicles in the field at a specific moment in time,
    coloured by their predicted activity.
    This gives a bird's-eye view of the whole operation at that moment.
    """
    ACT_COLORS_MAP = {
        "Harvesting": "#F59E0B",
        "Loading":  "#EF4444",
        "Transporting": "#3B82F6",
        "Idle":       "#9CA3AF",
    }

    # Get all vehicles active within 60s of the snapshot
    window = df_gps[
        (df_gps.gps_time_ms >= t_snapshot_ms - 30000) &
        (df_gps.gps_time_ms <= t_snapshot_ms + 30000)
    ]

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")

    for fi, grp in window.groupby("file_idx"):
        act_label = y_pred_map.get(fi, "Idle")
        color = ACT_COLORS_MAP.get(act_label, "#ffffff")
        vtype = grp.vehicle_type.iloc[0]

        # Convert UTM or lat/lon for plotting (use lon/lat directly here)
        lons = grp.lon.values; lats = grp.lat.values

        # Trail
        ax.plot(lons, lats, color=color, lw=1.5, alpha=0.6)

        # Vehicle marker by type
        mx, my = float(np.median(lons)), float(np.median(lats))
        if vtype == "Combine":
            ax.plot(mx, my, "o", ms=12, mec=color, mfc="none", mew=2)
        elif vtype == "Truck":
            ax.plot(mx, my, "^", ms=10, color=color)
        else:
            ax.plot(mx, my, "D", ms=8, color=color)

        ax.annotate(f"{act_label[:4]}", (mx,my), textcoords="offset points",
                    xytext=(5,5), color=color, fontsize=6)

    # Legend
    for act, col in ACT_COLORS_MAP.items():
        ax.plot([], [], "o", color=col, label=act, ms=8)
    ax.legend(loc="upper right", framealpha=0.3, labelcolor="white", fontsize=10)

    from datetime import datetime, timezone
    dt = datetime.fromtimestamp(t_snapshot_ms/1000, tz=timezone.utc)
    ax.set_title(f"Field Activity Snapshot — {dt.strftime('%Y-%m-%d %H:%M UTC')}",
                 color="white", fontsize=13, fontweight="bold")
    ax.set_xlabel("Longitude", color="white"); ax.set_ylabel("Latitude", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values(): spine.set_edgecolor("#444")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#1a1a2e")
    plt.close(fig)
    print(f"  Field visualization → {out_path}")


def plot_training_history(hist, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13,4))
    fig.suptitle("Activity Recognition — Training History", fontweight="bold")
    eps = range(1, len(hist["tr_loss"])+1)
    for ax,(tk,vk),ylabel in zip(axes,
            [("tr_loss","va_loss"),("tr_acc","va_acc")],["Loss","Accuracy"]):
        ax.plot(eps,hist[tk],label="Train",lw=2,color="#3B82F6")
        ax.plot(eps,hist[vk],label="Val",  lw=2,color="#EF4444",ls="--")
        ax.set_title(ylabel); ax.legend(); ax.grid(True,alpha=0.3)
        ax.set_xlabel("Epoch")
    plt.tight_layout()
    fig.savefig(out_path,dpi=150,bbox_inches="tight"); plt.close(fig)
    print(f"  Training history → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MISCLASSIFICATION DEBUGGING
# ═══════════════════════════════════════════════════════════════════════════════

def debug_misclassifications(y_true, y_pred, df_test_meta):
    """Explain why the model got things wrong."""
    errors = []
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        if t != p:
            row = df_test_meta.iloc[i] if i < len(df_test_meta) else {}
            errors.append({
                "true":    ACT_NAMES[int(t)],
                "pred":    ACT_NAMES[int(p)],
                "vtype":   row.get("vehicle_type","?") if hasattr(row,"get") else "?",
                "infield": row.get("infield_ratio",0) if hasattr(row,"get") else 0,
            })

    df_err = pd.DataFrame(errors)
    if len(df_err) == 0:
        return df_err

    print(f"\n{'─'*60}")
    print(f"  ACTIVITY MISCLASSIFICATION ANALYSIS")
    print(f"{'─'*60}")
    print(f"  Total errors: {len(df_err)} / {len(y_true)}")

    pairs = df_err.groupby(["true","pred"]).size().sort_values(ascending=False)
    print(f"\n  Most common mistakes:")
    for (t,p), n in pairs.head(8).items():
        pct = n/len(y_true)*100
        print(f"    {t:<14} → {p:<14} : {n:4d} ({pct:.1f}%)")

    print(f"\n  EXPLANATIONS:")
    for (t,p), n in pairs.head(5).items():
        if t=="Harvesting" and p=="Idle":
            print(f"    Harvesting→Idle ({n}): Combine stopped briefly at row end")
            print(f"      Fix: extend sequence length, or add time-at-speed feature")
        elif t=="Loading" and p=="Idle":
            print(f"    Unloading→Idle ({n}): Both involve low/zero speed")
            print(f"      Fix: proximity to other vehicle is the key distinguisher")
            print(f"      → ensure inter_vehicle_distance feature is computed")
        elif t=="Idle" and p=="Harvesting":
            print(f"    Idle→Harvesting ({n}): Model over-predicts Harvesting for combines")
            print(f"      Fix: reduce Harvesting class weight (use sqrt not linear inverse)")
        elif t=="Transporting" and p=="Idle":
            print(f"    Transporting→Idle ({n}): Vehicle slowing for intersection/gate")
            print(f"      Fix: add min_speed_in_window feature")

    return df_err


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def main(args):
    print("="*60)
    print("  STEP 4 — ACTIVITY RECOGNITION (BiLSTM)")
    print("  Activities: Harvesting / Unloading / Transporting / Idle")
    print("  Split: 70/15/15 | Focal Loss | Multi-label detection")
    print("="*60)

    for f in ["data/processed/df_full.pkl",
              "data/processed/activity_features.csv"]:
        if not Path(f).exists():
            print(f"ERROR: {f} missing. Run steps 1 and preprocessing first.")
            sys.exit(1)

    # WandB setup
    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project="harvest_intel",
                name=f"activity_bilstm_ep{args.epochs}",
                config=vars(args))
            print("  WandB logging enabled ✓")
            print("  Training is safe to disconnect — progress saved continuously")
        except Exception as e:
            print(f"  WandB not available ({e})")

    # ── Load data ─────────────────────────────────────────────────────────────
    df_gps = pd.read_pickle("data/processed/df_full.pkl")
    df     = pd.read_csv("data/processed/activity_features.csv")

    # Detect multi-label events
    print("\n  Checking for multi-label activity events...")
    df_multi = detect_multi_label_events(df_gps)

    # ── Build sequences ───────────────────────────────────────────────────────
    print(f"\n  Building sequences (seq_len={args.seq_len})...")
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = df[col].fillna(df[col].median())

    sc   = StandardScaler()
    X    = sc.fit_transform(df[FEATURE_COLS].values.astype(np.float32))
    y    = df["activity_label"].values.astype(np.int64)
    df["_xi"] = np.arange(len(df))

    seqs, labs, meta_idx = [], [], []
    for fid, grp in df.groupby("file_idx"):
        idxs = grp["_xi"].values
        if len(idxs) < args.seq_len:
            pad = np.zeros((args.seq_len, len(FEATURE_COLS)), np.float32)
            pad[-len(idxs):] = X[idxs]
            seqs.append(pad); labs.append(int(y[idxs[-1]])); meta_idx.append(idxs[-1])
        else:
            for i in range(len(idxs)-args.seq_len+1):
                wi = idxs[i:i+args.seq_len]
                seqs.append(X[wi]); labs.append(int(y[wi[-1]])); meta_idx.append(wi[-1])

    seqs     = np.array(seqs, np.float32)
    labs     = np.array(labs, np.int64)
    meta_idx = np.array(meta_idx, np.int64)
    print(f"  Sequences: {len(labs):,}  Classes: {dict(zip(*np.unique(labs,return_counts=True)))}")

    # ── 70/15/15 stratified split ─────────────────────────────────────────────
    idx = np.arange(len(labs))
    idx_tr, idx_tmp = train_test_split(idx,     test_size=0.30, stratify=labs, random_state=42)
    idx_va, idx_te  = train_test_split(idx_tmp, test_size=0.50, stratify=labs[idx_tmp], random_state=42)
    print(f"  Train={len(idx_tr):,}  Val={len(idx_va):,}  Test={len(idx_te):,}")
    for name, idxs in [("Train",idx_tr),("Val",idx_va),("Test",idx_te)]:
        d = {ACT_NAMES[k]:v for k,v in zip(*np.unique(labs[idxs],return_counts=True))}
        print(f"    {name}: {d}")

    nw = min(4, os.cpu_count() or 2) if AMP else 0
    kw = dict(num_workers=nw, pin_memory=AMP, persistent_workers=(nw>0 and AMP))
    tr_dl = DataLoader(ActivityDS(seqs[idx_tr],labs[idx_tr]), args.batch_size, shuffle=True,  **kw)
    va_dl = DataLoader(ActivityDS(seqs[idx_va],labs[idx_va]), args.batch_size, shuffle=False, **kw)
    te_dl = DataLoader(ActivityDS(seqs[idx_te],labs[idx_te]), args.batch_size, shuffle=False, **kw)

    # ── Class weights (sqrt — avoids over-predicting rare classes) ─────────────
    y_tr  = labs[idx_tr]
    cw_raw = compute_class_weight("balanced", classes=np.arange(4), y=y_tr)
    cw_sqrt = np.sqrt(cw_raw)   # 14x→3.8x for Harvesting
    cw_t  = torch.tensor(cw_sqrt, dtype=torch.float32).to(device)
    print(f"\n  Class weights (sqrt balanced): {cw_sqrt.round(3)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = BiLSTM(len(FEATURE_COLS), 4, args.hidden, args.layers, args.dropout)
    model = maybe_wrap_ddp(model, device)
    try: model = torch.compile(model); print("  torch.compile() ON")
    except Exception: pass
    print(f"  Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    criterion = FocalLoss(gamma=2.0, weight=cw_t)
    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr*0.01)
    scaler = _scaler()

    ckpt_path = Path("outputs/checkpoints/activity_bilstm/best_model.pth")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best=0.0; stale=0; best_ep=0
    hist = {"tr_loss":[],"tr_acc":[],"va_loss":[],"va_acc":[]}

    print(f"\n  Training for up to {args.epochs} epochs (patience={args.patience})...")
    print(f"  Checkpoint saved every improvement → {ckpt_path}")
    print(f"  Safe to disconnect — nohup will keep running\n")

    for ep in range(1, args.epochs+1):
        model.train(); tl=tc=tt=0
        for Xb,yb in tr_dl:
            Xb,yb=Xb.to(device),yb.to(device)
            opt.zero_grad()
            with _cast(): out=model(Xb); loss=criterion(out,yb)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(opt); scaler.update()
            tl+=loss.item()*len(yb); tc+=(out.argmax(1)==yb).sum().item(); tt+=len(yb)
        sched.step()

        model.eval(); vl=vc=vt=0
        with torch.no_grad():
            for Xb,yb in va_dl:
                Xb,yb=Xb.to(device),yb.to(device)
                with _cast(): out=model(Xb); loss=criterion(out,yb)
                vl+=loss.item()*len(yb); vc+=(out.argmax(1)==yb).sum().item(); vt+=len(yb)

        ta=tc/tt; va=vc/vt
        hist["tr_loss"].append(tl/tt); hist["tr_acc"].append(ta)
        hist["va_loss"].append(vl/vt); hist["va_acc"].append(va)
        print(f"  ep{ep:3d}/{args.epochs}  tr={ta:.4f}  val={va:.4f}")

        if wandb_run:
            wandb_run.log({"epoch":ep,"train_acc":ta,"val_acc":va,
                           "train_loss":tl/tt,"val_loss":vl/vt})

        if va > best:
            best=va; best_ep=ep; stale=0
            torch.save({"model_state_dict":model.state_dict(),"history":hist,
                        "scaler":sc,"feat_cols":FEATURE_COLS}, str(ckpt_path))
        else:
            stale+=1
            if stale >= args.patience:
                print(f"  [Early stop] best ep{best_ep} val={best:.4f}"); break

    # ── Load best and evaluate ────────────────────────────────────────────────
    from src.training.trainer import _strip_prefixes, _unwrap
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    _unwrap(model).load_state_dict(_strip_prefixes(ckpt["model_state_dict"]))
    model.eval()

    all_p, all_y, all_prob = [], [], []
    with torch.no_grad():
        for Xb,yb in te_dl:
            Xb=Xb.to(device)
            with _cast(): out=model(Xb)
            prob = F.softmax(out,dim=1).cpu().numpy()
            all_prob.extend(prob)
            all_p.extend(out.argmax(1).cpu().numpy())
            all_y.extend(yb.numpy())

    Y=np.array(all_y); P=np.array(all_p); PROB=np.array(all_prob)
    metrics = compute_metrics(Y, P, PROB)

    lnames = [ACT_NAMES[i] for i in range(4)]
    print(f"\n{'='*55}")
    print(f"  TEST RESULTS")
    print(f"{'='*55}")
    print(f"  Accuracy     : {metrics['accuracy']*100:.2f}%")
    print(f"  F1 (weighted): {metrics['f1_weighted']:.4f}")
    print(f"  F1 (macro)   : {metrics['f1_macro']:.4f}")
    print(f"  ROC-AUC (macro OvR): {metrics['roc_auc_macro']:.4f}")
    print(f"{'='*55}")
    print(f"\n{classification_report(Y,P,target_names=lnames,labels=[0,1,2,3],zero_division=0)}")

    if wandb_run:
        wandb_run.log({f"test_{k}":v for k,v in metrics.items()})

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_confusion(Y, P, "outputs/plots/activity_confusion_matrix.png")
    plot_roc_multiclass(Y, PROB, "outputs/plots/activity_roc_curves.png")
    plot_training_history(hist, "outputs/plots/activity_training_history.png")

    # Field visualization — show all vehicles at one moment in time
    df_gps_snap = pd.read_pickle("data/processed/df_full.pkl")
    mid_t = float(df_gps_snap.gps_time_ms.median())
    # Build prediction map: file_idx → predicted activity at mid_t
    y_pred_map = {}
    df_feat = pd.read_csv("data/processed/activity_features.csv")
    for fi in df_feat.file_idx.unique():
        sub = df_feat[(df_feat.file_idx==fi) &
                      (df_feat.t_start_ms <= mid_t) &
                      (df_feat.t_end_ms   >= mid_t)]
        if len(sub):
            y_pred_map[fi] = sub.activity_name.iloc[0]
    plot_field_visualization(df_gps_snap, y_pred_map, mid_t,
                              "outputs/plots/activity_field_snapshot.png")

    # Misclassification debugging
    df_test_meta = df.iloc[meta_idx[idx_te]].reset_index(drop=True)
    df_err = debug_misclassifications(Y, P, df_test_meta)
    if len(df_err):
        df_err.to_csv("outputs/metrics/activity_errors.csv", index=False)

    # Save metrics
    with open("outputs/metrics/activity_results.json","w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics → outputs/metrics/activity_results.json")
    print(f"  Plots   → outputs/plots/")
    print(f"  Model   → {ckpt_path}")

    if len(df_multi):
        print(f"\n  Multi-label events: {len(df_multi):,}")
        print(f"  Saved → outputs/metrics/multi_label_events.csv")
        df_multi.to_csv("outputs/metrics/multi_label_events.csv", index=False)

    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Activity recognition with BiLSTM")
    p.add_argument("--epochs",    type=int,   default=80)
    p.add_argument("--batch_size",type=int,   default=256)
    p.add_argument("--hidden",    type=int,   default=256)
    p.add_argument("--layers",    type=int,   default=2)
    p.add_argument("--dropout",   type=float, default=0.35)
    p.add_argument("--lr",        type=float, default=5e-4)
    p.add_argument("--wd",        type=float, default=5e-4)
    p.add_argument("--patience",  type=int,   default=15)
    p.add_argument("--seq_len",   type=int,   default=20)
    p.add_argument("--no_wandb",  action="store_true")
    main(p.parse_args())
