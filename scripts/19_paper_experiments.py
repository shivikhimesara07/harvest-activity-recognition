#!/usr/bin/env python3
"""
PAPER EXPERIMENTS — GPS track + satellite imagery, three reportable tasks.

  TASK 1  Multi-label activity, per vehicle-window, four independent sigmoid
          heads so one window can carry several labels at once.
            Loading    REAL  - window overlaps a decoded partner_receiving_from
                               link (observed vehicle-to-vehicle transfer)
            Unloading  REAL  - window overlaps a decoded partner_giving_to link
            Harvesting DERIV - archive's own decode rule, mat_loader.py:99:
                               in-field AND 0.5 <= speed <= 4.5 (combines)
            Idle       DERIV - not moving, not transferring
          The derived pair is reproduced from its own defining inputs, so it
          scores ~1.0 by construction: report AGREEMENT, never detection. The
          Loading/Unloading heads are the result. Ablation --image_mode
          none|frozen isolates what imagery contributes.

  TASK 2  In-field vs off-field from IMAGERY ALONE (no GPS at all).
          The label comes from the archive's field assignment
          (mat_loader.py:180, loc_col != -100), i.e. geometry, NOT speed --
          so unlike Harvesting there is nothing circular here. This is the
          cleanest demonstration that the pictures carry real information: a
          satellite patch shows field vs road vs farmyard, and GPS speed does
          not. A gps_only arm is run alongside for contrast.

  TASK 3  Combines only, the dual-label case: Harvesting AND Unloading at the
          same moment (1,085 windows). Reported from the Task 1 heads. Its
          difficulty is carried entirely by Unloading, since Harvesting is
          near-deterministic -- say so when reporting.

TEMPORAL CONTEXT (--context K)
  A grain transfer runs ~90 s median, longer than one 60 s window, so the
  windows either side carry real evidence. K concatenates the features of the
  K windows before and after (same vehicle, contiguous 30 s stride only; edges
  are zero-padded with a validity flag). K=0 reproduces the per-window model.

LEAKAGE NOTES -- both were real bugs here, keep them fixed
  * Image features must come from a backbone that never trained on this data
    (script 17). data/processed/img_features.npy came from a CNN carrying a
    4-class ACTIVITY head trained on these same labels under a single fixed
    split, while these models cross-validate -- it leaks test labels.
  * Every window must have an image. The original set was rendered with
    --needed_only (labelled windows only), which made 97.9% of imaged truck
    windows Loading vs 1.3% of non-imaged: mere image PRESENCE gave the label
    away. Rendering all 28,473 windows removes that.

Splits: 5-fold GroupKFold on vehicle_id, asserted. Per-class decision
thresholds are chosen on a validation split carved from train, never on test.

Usage:
  python scripts/19_paper_experiments.py --image_mode none
  python scripts/19_paper_experiments.py --image_mode frozen --context 2
Output:
  outputs/metrics/paper_<task>_<image_mode>_ctx<K>.json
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
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit,
                                     StratifiedGroupKFold)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             accuracy_score, precision_score, recall_score)

from src.utils.gpu_utils import get_device, set_seeds

FEATS_CSV = "data/processed/activity_features.csv"
RAW_COMPACT = "data/processed/df_compact.csv.gz"
RAW_PKL = "data/processed/df_full.pkl"
IMG_MANIFEST = "data/images/labels.csv"
DEFAULT_FEATS = "data/processed/img_features_imagenet.npy"

CLASSES = ["Harvesting", "Loading", "Unloading", "Idle"]
REAL = {"Loading", "Unloading"}
STRIDE_MS = 30_000

DROP_ALWAYS = ["file_idx", "vehicle_id", "vehicle_type", "t_start_ms", "t_end_ms",
               "activity_label", "activity_name", "gt_ratio", "is_gt_window",
               "partner_receiving_from", "partner_giving_to"]


# ══════════════════════════════════════════════════════════════════════════
# Data
# ══════════════════════════════════════════════════════════════════════════

def load_all(args):
    f = pd.read_csv(FEATS_CSV)
    f = f.sort_values(["vehicle_id", "t_start_ms"]).reset_index(drop=True)

    raw = (pd.read_csv(RAW_COMPACT) if Path(RAW_COMPACT).exists()
           else pd.read_pickle(RAW_PKL))
    raw["_b"] = (raw.gps_time_ms // STRIDE_MS).astype("int64")
    give = set(zip(raw.loc[raw.partner_giving_to.notna(), "file_idx"],
                   raw.loc[raw.partner_giving_to.notna(), "_b"]))
    recv = set(zip(raw.loc[raw.partner_receiving_from.notna(), "file_idx"],
                   raw.loc[raw.partner_receiving_from.notna(), "_b"]))
    b = (f.t_start_ms // STRIDE_MS).astype("int64").values
    fi = f.file_idx.values
    f["Unloading"] = [int((a, x) in give or (a, x + 1) in give) for a, x in zip(fi, b)]
    f["Loading"] = [int((a, x) in recv or (a, x + 1) in recv) for a, x in zip(fi, b)]
    # archive's own decode thresholds (mat_loader.py:99)
    f["Harvesting"] = ((f.vehicle_type == "Combine") & (f.infield_ratio > 0.5) &
                       (f.speed_mean.between(0.5, 4.5))).astype(int)
    f["Idle"] = ((f.speed_mean < 0.045) & (f.Unloading == 0) &
                 (f.Loading == 0)).astype(int)
    f["InField"] = (f.infield_ratio > 0.5).astype(int)   # archive geometry label

    man = pd.read_csv(IMG_MANIFEST).reset_index().rename(columns={"index": "_row"})
    emb = np.load(args.image_feats)
    if len(emb) != len(man):
        sys.exit(f"  ERROR: {args.image_feats} has {len(emb)} rows but "
                 f"{IMG_MANIFEST} has {len(man)} — re-run script 17.")
    key = f[["file_idx", "t_start_ms"]].merge(
        man[["file_idx", "t_start_ms", "_row"]], on=["file_idx", "t_start_ms"], how="left")
    has = key._row.notna().values
    img = np.zeros((len(f), emb.shape[1]), dtype=np.float32)
    img[has] = emb[key._row[has].astype(int).values]

    # per-second inter-vehicle geometry (script 20): closest approach and dwell
    # time to the nearest vehicle OF EACH TYPE, which the window-averaged
    # proximity features in activity_features.csv cannot express
    if args.extra_feats and Path(args.extra_feats).exists():
        ex = pd.read_csv(args.extra_feats)
        # join on second, since t_start_ms was floored when the file was built
        ex["_k"] = (ex.t_start_ms // 1000).astype("int64")
        f["_k"] = (f.t_start_ms // 1000).astype("int64")
        before = len(f)
        f = f.merge(ex.drop(columns=["t_start_ms"]), on=["file_idx", "_k"], how="left")
        assert len(f) == before, "pair-feature merge changed row count"
        new = [c for c in ex.columns if c not in ("file_idx", "t_start_ms", "_k")]
        f[new] = f[new].fillna(5000.0 if False else 0.0)
        print(f"  merged {len(new)} pair-geometry features "
              f"({f[new[0]].notna().mean()*100:.1f}% matched)")
        f = f.drop(columns=["_k"])

    gps_cols = [c for c in f.columns if c not in DROP_ALWAYS + CLASSES + ["InField"]]
    return f, gps_cols, img, has


def context_index(f, k):
    """(N, 2k+1) row indices of the contiguous neighbours of each window.

    Out-of-range or non-contiguous neighbours point back at the row itself and
    are flagged invalid, so the model can tell a real neighbour from padding.
    """
    n = len(f)
    idx = np.tile(np.arange(n)[:, None], (1, 2 * k + 1))
    valid = np.zeros((n, 2 * k + 1), dtype=np.float32)
    valid[:, k] = 1.0
    if k == 0:
        return idx, valid
    t = f.t_start_ms.values
    vid = f.vehicle_id.values
    for off in range(-k, k + 1):
        if off == 0:
            continue
        j = np.arange(n) + off
        ok = (j >= 0) & (j < n)
        jj = np.clip(j, 0, n - 1)
        ok &= (vid[jj] == vid) & (np.abs(t[jj] - t) == abs(off) * STRIDE_MS)
        col = off + k
        idx[ok, col] = jj[ok]
        valid[ok, col] = 1.0
    return idx, valid


class DS(Dataset):
    def __init__(self, x, y):
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class Net(nn.Module):
    def __init__(self, n_in, n_out, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout / 2),
            nn.Linear(hidden // 2, n_out))

    def forward(self, x):
        return self.net(x)


class SeqNet(nn.Module):
    """Sequence encoder over the 2K+1 context windows.

    Flattening the context into one long vector throws away the fact that the
    windows are ordered and that the centre one is the prediction target. A
    transfer is a trajectory through time -- approach, alongside, depart -- so
    the model is given the sequence and allowed to encode that structure.

    gru          bidirectional GRU, final states concatenated with the centre
                 timestep (the window actually being labelled)
    transformer  self-attention over the sequence with a learned position
                 embedding, mean-pooled and concatenated with the centre step
    """

    def __init__(self, n_feat, n_steps, n_out, hidden=256, dropout=0.3,
                 kind="gru", nhead=4, layers=2):
        super().__init__()
        self.kind, self.n_steps = kind, n_steps
        self.inp = nn.Sequential(nn.Linear(n_feat, hidden), nn.ReLU(),
                                 nn.Dropout(dropout))
        if kind == "gru":
            self.enc = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                              bidirectional=True,
                              dropout=dropout if layers > 1 else 0.0)
            pooled = hidden * 2
        else:
            self.pos = nn.Parameter(torch.zeros(1, n_steps, hidden))
            layer = nn.TransformerEncoderLayer(hidden, nhead, hidden * 2, dropout,
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers)
            pooled = hidden
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(pooled + hidden, hidden), nn.ReLU(),
            nn.Dropout(dropout / 2), nn.Linear(hidden, n_out))

    def forward(self, x):                      # x: (B, T, F)
        h = self.inp(x)
        centre = h[:, self.n_steps // 2, :]     # the window being labelled
        if self.kind == "gru":
            o, _ = self.enc(h)
            z = o[:, -1, :]
        else:
            z = self.enc(h + self.pos).mean(1)
        return self.head(torch.cat([z, centre], dim=1))


class CrossAttnNet(nn.Module):
    """GPS context queries the satellite image sequence.

    The GPS stream is encoded first (BiLSTM or Transformer); its representation
    forms a single query that attends over the per-window image embeddings as
    keys and values. The model can therefore pick out the frames that matter --
    the moment a second vehicle is alongside -- instead of mean-pooling all
    2K+1 frames equally, which is the inductive bias transfer detection wants.

    Expects each timestep laid out as [gps (n_gps) | image (n_img) | valid (1)].
    """

    def __init__(self, n_gps, n_img, n_steps, n_out, hidden=256, dropout=0.3,
                 kind="gru", nhead=4, layers=2):
        super().__init__()
        self.n_gps, self.n_img, self.n_steps, self.kind = n_gps, n_img, n_steps, kind
        self.gps_in = nn.Sequential(nn.Linear(n_gps + 1, hidden), nn.ReLU(),
                                    nn.Dropout(dropout))
        if kind == "gru":
            self.enc = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                              bidirectional=True,
                              dropout=dropout if layers > 1 else 0.0)
            qdim = hidden * 2
        else:
            self.pos = nn.Parameter(torch.zeros(1, n_steps, hidden))
            layer = nn.TransformerEncoderLayer(hidden, nhead, hidden * 2, dropout,
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers)
            qdim = hidden
        self.q = nn.Linear(qdim, hidden)
        self.img_in = nn.Sequential(nn.Linear(n_img, hidden), nn.ReLU(),
                                    nn.Dropout(dropout))
        self.attn = nn.MultiheadAttention(hidden, nhead, dropout=dropout,
                                          batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(qdim + hidden, hidden), nn.ReLU(),
            nn.Dropout(dropout / 2), nn.Linear(hidden, n_out))

    def forward(self, x):                               # (B, T, n_gps+n_img+1)
        gps = torch.cat([x[..., :self.n_gps], x[..., -1:]], dim=-1)
        img = x[..., self.n_gps:self.n_gps + self.n_img]
        h = self.gps_in(gps)
        if self.kind == "gru":
            o, _ = self.enc(h)
            z = o[:, -1, :]
        else:
            z = self.enc(h + self.pos).mean(1)
        attended, _ = self.attn(self.q(z).unsqueeze(1), self.img_in(img),
                                self.img_in(img))
        return self.head(torch.cat([z, attended.squeeze(1)], dim=1))


def build_model(args, X, n_out, fusion=False):
    # Cross-modal attention needs a second modality to attend over. With
    # --image_mode none there are no image features, and CrossAttnNet would
    # attend over constant bias vectors -- a degenerate model reported as if
    # it were a GPS-only cross-attention baseline. Fall back to the plain
    # sequence encoder and say so; cross-attention has no GPS-only variant.
    cross = args.model.startswith("crossattn") and getattr(args, "_n_img", 0) > 0
    if args.model.startswith("crossattn") and not cross and fusion:
        print("  [arch] --image_mode none: no second modality to attend over; "
              "using the plain sequence encoder (this is not a cross-attention "
              "result)")
    if X.ndim == 3 and cross and fusion:
        kind = "transformer" if args.model.endswith("transformer") else "gru"
        return CrossAttnNet(args._n_gps, args._n_img, X.shape[1], n_out,
                            args.hidden, args.dropout, kind=kind,
                            layers=args.layers)
    if X.ndim == 3:
        # single-modality tasks fall back to the plain sequence encoder
        kind = "transformer" if args.model.endswith("transformer") else "gru"
        return SeqNet(X.shape[2], X.shape[1], n_out, args.hidden, args.dropout,
                      kind=kind if cross else args.model, layers=args.layers)
    return Net(X.shape[1], n_out, args.hidden, args.dropout)


def smooth(p, sub, k):
    """Rolling mean of predicted probability over +/-k contiguous windows of the
    same vehicle. A transfer spans several windows, so an isolated high score is
    usually a false alarm and an isolated dip inside a real event is noise;
    averaging over the neighbourhood removes both. Applied to test predictions
    only -- it uses no labels.
    """
    if k <= 0:
        return p
    out = p.copy()
    order = np.lexsort((sub.t_start_ms.values, sub.vehicle_id.values))
    vid = sub.vehicle_id.values[order]
    t = sub.t_start_ms.values[order]
    q = p[order]
    r = q.copy()
    for i in range(len(q)):
        lo = hi = i
        while lo - 1 >= 0 and vid[lo - 1] == vid[i] and t[i] - t[lo - 1] <= k * STRIDE_MS:
            lo -= 1
        while hi + 1 < len(q) and vid[hi + 1] == vid[i] and t[hi + 1] - t[i] <= k * STRIDE_MS:
            hi += 1
        r[i] = q[lo:hi + 1].mean()
    out[order] = r
    return out


def event_scores(y, pred, sub):
    """Event-level detection: group contiguous positive windows of one vehicle
    into events, then ask whether each event was detected at all.

    Per-window scoring punishes missing any single window inside a ~90 s
    transfer that was otherwise found. Operationally the question is whether
    the transfer was detected, which is what this measures.
    """
    order = np.lexsort((sub.t_start_ms.values, sub.vehicle_id.values))
    vid, t = sub.vehicle_id.values[order], sub.t_start_ms.values[order]
    yy, pp = y[order].astype(int), pred[order].astype(int)

    def runs(mask):
        out, i = [], 0
        while i < len(mask):
            if mask[i]:
                j = i
                while (j + 1 < len(mask) and mask[j + 1] and vid[j + 1] == vid[i]
                       and t[j + 1] - t[j] <= STRIDE_MS):
                    j += 1
                out.append((i, j))
                i = j + 1
            else:
                i += 1
        return out

    true_ev, pred_ev = runs(yy == 1), runs(pp == 1)
    if not true_ev:
        return dict(ev_recall=np.nan, ev_precision=np.nan, ev_f1=np.nan, n_events=0)
    hit = sum(1 for a, b in true_ev if pp[a:b + 1].any())
    ok = sum(1 for a, b in pred_ev if yy[a:b + 1].any())
    rec = hit / len(true_ev)
    prec = ok / len(pred_ev) if pred_ev else 0.0
    f1 = 0.0 if rec + prec == 0 else 2 * rec * prec / (rec + prec)
    return dict(ev_recall=rec, ev_precision=prec, ev_f1=f1, n_events=len(true_ev))


def predict(model, dl, device):
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for x, y in dl:
            P.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
            Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)


def train_fold_gb(Xtr, ytr, Xva, yva, Xte, yte, args, device, watch_cols):
    """Gradient-boosted trees, one binary model per output column.

    Same interface as train_fold so the two are interchangeable. On tabular
    features of this size trees are a strong baseline -- and on an earlier
    combine-only unloading test they beat the sequence model by a wide margin,
    so the comparison is worth reporting either way.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    n_out = ytr.shape[1]
    p = np.zeros((len(Xte), n_out), dtype=np.float32)
    vp = np.zeros((len(Xva), n_out), dtype=np.float32)
    thr = np.full(n_out, 0.5)
    grid = np.linspace(0.05, 0.95, 91)
    for j in range(n_out):
        if ytr[:, j].min() == ytr[:, j].max():
            continue
        m = HistGradientBoostingClassifier(
            max_iter=args.gb_iters, learning_rate=0.06, max_leaf_nodes=63,
            min_samples_leaf=30, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15, random_state=42)
        m.fit(Xtr, ytr[:, j])
        p[:, j] = m.predict_proba(Xte)[:, 1]
        vp[:, j] = m.predict_proba(Xva)[:, 1]
        if yva[:, j].min() != yva[:, j].max():
            thr[j] = grid[int(np.argmax([f1_score(yva[:, j], (vp[:, j] >= t).astype(int),
                                                  zero_division=0) for t in grid]))]
    return p, yte, thr, 0, vp, yva


def train_fold(Xtr, ytr, Xva, yva, Xte, yte, args, device, watch_cols,
               fusion=False):
    """Early stopping on mean validation PR-AUC over watch_cols; per-column
    thresholds then chosen on validation to maximise F1."""
    model = build_model(args, Xtr, ytr.shape[1], fusion=fusion).to(device)
    if fusion and not getattr(args, "_announced", False):
        print(f"  [arch] fusion model = {type(model).__name__}"
              f"  input {tuple(Xtr.shape[1:])}")
        args._announced = True
    pw = torch.tensor([(len(ytr) - ytr[:, j].sum()) / max(ytr[:, j].sum(), 1)
                       for j in range(ytr.shape[1])]).clamp(0.5, 10.0)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    mk = lambda X, y, sh: DataLoader(DS(X, y), args.batch_size, shuffle=sh,
                                     num_workers=args.workers)
    tr_dl, va_dl, te_dl = mk(Xtr, ytr, True), mk(Xva, yva, False), mk(Xte, yte, False)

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
        s = [average_precision_score(vy[:, j], vp[:, j]) for j in watch_cols
             if vy[:, j].min() != vy[:, j].max()]
        if not s:
            continue
        m = float(np.mean(s))
        if m > best:
            best, best_ep, bad, best_state = m, ep, 0, deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    vp, vy = predict(model, va_dl, device)
    grid = np.linspace(0.05, 0.95, 91)
    thr = np.full(ytr.shape[1], 0.5)
    for j in range(ytr.shape[1]):
        if vy[:, j].min() == vy[:, j].max():
            continue
        thr[j] = grid[int(np.argmax([f1_score(vy[:, j], (vp[:, j] >= t).astype(int),
                                              zero_division=0) for t in grid]))]
    p, yy = predict(model, te_dl, device)
    return p, yy, thr, best_ep, vp, vy


def score_into(store, name, y, p, thr):
    pred = (p >= thr).astype(int)
    s = store.setdefault(name, {k: [] for k in
                                ["roc", "pr", "f1", "acc", "prec", "rec", "prev"]})
    s["roc"].append(roc_auc_score(y, p) if y.min() != y.max() else np.nan)
    s["pr"].append(average_precision_score(y, p))
    s["f1"].append(f1_score(y, pred, zero_division=0))
    s["acc"].append(accuracy_score(y, pred))
    s["prec"].append(precision_score(y, pred, zero_division=0))
    s["rec"].append(recall_score(y, pred, zero_division=0))
    s["prev"].append(float(y.mean()))


def summarise(store):
    return {k: {m: [float(np.nanmean(v)), float(np.nanstd(v))] for m, v in d.items()}
            for k, d in store.items()}


def show(title, res, note=""):
    print(f"\n  {title}")
    if note:
        print(f"    {note}")
    print(f"    {'':16s} {'ROC':>13s} {'PR-AUC':>13s} {'F1':>13s} {'acc':>13s}  base")
    for k, r in res.items():
        print(f"    {k:16s} {r['roc'][0]:.3f}±{r['roc'][1]:.3f} "
              f"{r['pr'][0]:.3f}±{r['pr'][1]:.3f} "
              f"{r['f1'][0]:.3f}±{r['f1'][1]:.3f} "
              f"{r['acc'][0]:.3f}±{r['acc'][1]:.3f}  {1-r['prev'][0]:.3f}")


# ══════════════════════════════════════════════════════════════════════════

def main(args):
    set_seeds(42)
    device = torch.device(args.device) if args.device else get_device()
    Path("outputs/metrics").mkdir(parents=True, exist_ok=True)

    f, gps_cols, img, has = load_all(args)
    y_act = f[CLASSES].values.astype(np.float32)
    y_if = f[["InField"]].values.astype(np.float32)
    groups = f.vehicle_id.values
    cidx, cval = context_index(f, args.context)

    print("=" * 78)
    print("  PAPER EXPERIMENTS — GPS track + satellite imagery")
    print("=" * 78)
    print(f"  device {device}   image_mode {args.image_mode}   context ±{args.context}"
          f"   feats {Path(args.image_feats).name}")
    print(f"  windows {len(f):,}   imaged {int(has.sum()):,}/{len(f):,}"
          f"   vehicles {f.vehicle_id.nunique()}")
    for j, c in enumerate(CLASSES):
        print(f"    {'REAL   ' if c in REAL else 'derived'} {c:11s} "
              f"{int(y_act[:, j].sum()):6d} ({y_act[:, j].mean()*100:5.2f}%)")
    print(f"    label    InField     {int(y_if.sum()):6d} ({y_if.mean()*100:5.2f}%)"
          f"   [archive geometry, not speed]")
    dual = ((f.Harvesting == 1) & (f.Unloading == 1)).values
    is_comb = (f.vehicle_type == "Combine").values
    print(f"  combines {int(is_comb.sum()):,}   dual-label (Harvesting AND Unloading) "
          f"{int(dual.sum()):,}")

    gps_raw = f[gps_cols].fillna(0).values.astype(np.float32)
    t1, t2, t3, t1s = {}, {}, {}, {}
    ev_store = {}
    dual_store = {k: [] for k in ["f1", "prec", "rec", "support"]}

    # Stratify the vehicle grouping on vehicle TYPE. Plain GroupKFold splits
    # all 49 vehicles without regard to type, so the 13 combines land
    # unevenly: one fold drew a single combine with 2 dual-label windows,
    # where F1 on two positives is near-random and produced a reported
    # 0.685 +/- 0.344. Stratifying gives every fold 2-3 combines and
    # 140-256 dual windows. Vehicles still never cross the split.
    splitter = (StratifiedGroupKFold(n_splits=args.kfold, shuffle=True,
                                     random_state=42)
                .split(gps_raw, f.vehicle_type.values, groups)
                if args.stratify_type else
                GroupKFold(n_splits=args.kfold).split(gps_raw, y_act[:, 2], groups))
    for k, (tr, te) in enumerate(splitter, 1):
        s_tr, s_va = next(GroupShuffleSplit(n_splits=1, test_size=args.val_frac,
                                            random_state=42
                                            ).split(tr, y_act[tr, 2], groups[tr]))
        tr_i, va_i = tr[s_tr], tr[s_va]
        assert not (set(groups[tr_i]) & set(groups[te])), "group leakage!"
        assert not (set(groups[va_i]) & set(groups[te])), "group leakage!"

        # scale on train rows only; clip because spd_sim reaches -9.79e6
        sc = StandardScaler().fit(gps_raw[tr_i])
        g = np.clip(sc.transform(gps_raw), -10, 10).astype(np.float32)

        # every model except the flat MLP consumes a (N, T, F) sequence;
        # omitting the crossattn_* names here silently fed them 2-D input and
        # fell back to Net(), making those runs duplicates of --model mlp
        seq = args.model != "mlp"
        T = cidx.shape[1]
        if seq:
            # (N, T, F): one timestep per context window, image features
            # appended per timestep, plus a validity flag for padded edges
            parts = []
            for c in range(T):
                step = [g[cidx[:, c]] * cval[:, c:c + 1]]
                if args.image_mode != "none":
                    step.append(img[cidx[:, c]] * cval[:, c:c + 1])
                step.append(cval[:, c:c + 1])
                parts.append(np.hstack(step))
            X1 = np.stack(parts, axis=1).astype(np.float32)
            gctx = np.concatenate([g[cidx[:, c]] * cval[:, c:c + 1]
                                   for c in range(T)] + [cval], axis=1)
        else:
            gctx = np.concatenate([g[cidx[:, c]] * cval[:, c:c + 1]
                                   for c in range(T)] + [cval], axis=1)
            if args.image_mode == "none":
                im = np.zeros((len(f), 0), dtype=np.float32)
            else:
                im = np.concatenate([img[cidx[:, c]] * cval[:, c:c + 1]
                                     for c in range(T)], axis=1)
            X1 = np.hstack([gctx, im]).astype(np.float32)

        # ── Task 1: multi-label activity ────────────────────────────────
        fit = train_fold
        args._n_gps, args._n_img = g.shape[1], (0 if args.image_mode == "none"
                                                else img.shape[1])
        p, yy, thr, ep, vp, vy = fit(
            X1[tr_i], y_act[tr_i], X1[va_i], y_act[va_i], X1[te], y_act[te],
            args, device, watch_cols=[CLASSES.index(c) for c in REAL],
            fusion=True)
        for j, c in enumerate(CLASSES):
            score_into(t1, c, yy[:, j], p[:, j], thr[j])

        # ── smoothed + event-level scoring for the REAL classes ─────────
        sub_te, sub_va = f.iloc[te], f.iloc[va_i]
        grid = np.linspace(0.05, 0.95, 91)
        for c in REAL:
            j = CLASSES.index(c)
            sv = smooth(vp[:, j], sub_va, args.smooth)
            st = smooth(p[:, j], sub_te, args.smooth)
            # threshold re-tuned on SMOOTHED validation scores, never on test
            th = grid[int(np.argmax([f1_score(vy[:, j], (sv >= t).astype(int),
                                              zero_division=0) for t in grid]))]
            score_into(t1s, c, yy[:, j], st, th)
            ev = event_scores(yy[:, j], (st >= th).astype(int), sub_te)
            for m, v in ev.items():
                ev_store.setdefault(c, {}).setdefault(m, []).append(v)

        # ── Task 3: combine dual-label, from the same heads ─────────────
        m = is_comb[te]
        dh = (p[m, 0] >= thr[0]) & (p[m, 2] >= thr[2])
        dt = dual[te][m]
        dual_store["f1"].append(f1_score(dt, dh, zero_division=0))
        dual_store["prec"].append(precision_score(dt, dh, zero_division=0))
        dual_store["rec"].append(recall_score(dt, dh, zero_division=0))
        dual_store["support"].append(int(dt.sum()))
        for j, c in zip([0, 2], ["Harvesting", "Unloading"]):
            score_into(t3, c + "|combine", yy[m, j], p[m, j], thr[j])

        # ── Task 2: in-field, imagery alone vs GPS alone ────────────────
        if seq:
            Ximg = np.stack([np.hstack([img[cidx[:, c]] * cval[:, c:c + 1],
                                        cval[:, c:c + 1]]) for c in range(T)],
                            axis=1).astype(np.float32)
        else:
            Ximg = np.concatenate([img[cidx[:, c]] * cval[:, c:c + 1]
                                   for c in range(T)], axis=1).astype(np.float32)
        pi, yi, ti, _, _, _ = fit(Ximg[tr_i], y_if[tr_i], Ximg[va_i], y_if[va_i],
                                  Ximg[te], y_if[te], args, device, watch_cols=[0])
        score_into(t2, "image_only", yi[:, 0], pi[:, 0], ti[0])
        # The in-field GPS arm must NOT see infield_ratio: the label is
        # infield_ratio > 0.5, so leaving it in makes this arm trivially
        # perfect (1.000) and the comparison against imagery meaningless.
        keep = [i for i, c in enumerate(gps_cols) if c != "infield_ratio"]
        gk = g[:, keep]
        if seq:
            gif = np.stack([np.hstack([gk[cidx[:, c]] * cval[:, c:c + 1],
                                       cval[:, c:c + 1]]) for c in range(T)],
                           axis=1).astype(np.float32)
        else:
            gif = np.concatenate([gk[cidx[:, c]] * cval[:, c:c + 1]
                                  for c in range(T)] + [cval],
                                 axis=1).astype(np.float32)
        pg, yg, tg, _, _, _ = fit(gif[tr_i], y_if[tr_i], gif[va_i], y_if[va_i],
                                  gif[te], y_if[te], args, device, watch_cols=[0])
        score_into(t2, "gps_only", yg[:, 0], pg[:, 0], tg[0])

        print(f"  fold {k}/{args.kfold} [ep {ep:>2d}]  Load PR {t1['Loading']['pr'][-1]:.3f}"
              f"  Unload PR {t1['Unloading']['pr'][-1]:.3f}"
              f"  InField(img) acc {t2['image_only']['acc'][-1]:.3f}"
              f"  dual F1 {dual_store['f1'][-1]:.3f}")

    r1, r2, r3, r1s = summarise(t1), summarise(t2), summarise(t3), summarise(t1s)
    show("TASK 1 — multi-label activity (all vehicles)", r1,
         "Harvesting/Idle reproduce their own defining inputs: agreement, not detection.")
    show(f"TASK 1b — REAL classes, predictions smoothed over ±{args.smooth} windows", r1s)
    rev = {c: {m: [float(np.nanmean(v)), float(np.nanstd(v))] for m, v in d.items()}
           for c, d in ev_store.items()}
    print(f"\n  TASK 1c — EVENT-level detection (a transfer spans several windows;")
    print(f"            this asks whether the event was found at all)")
    for c, r in rev.items():
        print(f"    {c:11s} recall {r['ev_recall'][0]:.3f}±{r['ev_recall'][1]:.3f}   "
              f"precision {r['ev_precision'][0]:.3f}   "
              f"F1 {r['ev_f1'][0]:.3f}±{r['ev_f1'][1]:.3f}   "
              f"events {r['n_events'][0]:.0f}/fold")
    show("TASK 2 — in-field vs off-field", r2,
         "Label is archive geometry, not speed. image_only uses NO GPS.")
    show("TASK 3 — combines only (dual-label pair)", r3)
    d = {k: [float(np.mean(v)), float(np.std(v))] for k, v in dual_store.items()}
    print(f"\n    DUAL (Harvesting AND Unloading, combines): "
          f"F1 {d['f1'][0]:.3f}±{d['f1'][1]:.3f}  "
          f"precision {d['prec'][0]:.3f}  recall {d['rec'][0]:.3f}  "
          f"support {d['support'][0]:.0f}/fold")
    print("    Difficulty is carried by Unloading; Harvesting is near-deterministic.")

    tag = f"{args.image_mode}_ctx{args.context}"
    out = {"config": vars(args), "task1_activity": r1, "task1b_smoothed": r1s,
           "task1c_event_level": rev, "task2_infield": r2,
           "task3_combine": r3, "dual_activity": d}
    dest = f"outputs/metrics/paper_{tag}.json"
    with open(dest, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n  → {dest}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image_mode", choices=["none", "frozen"], default="frozen")
    p.add_argument("--image_feats", default=DEFAULT_FEATS)
    p.add_argument("--model", default="gru",
                   choices=["mlp", "gru", "transformer",
                            "crossattn_gru", "crossattn_transformer"],
                   help="gru/transformer encode the context windows as a "
                        "sequence; mlp flattens them")
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--gb_iters", type=int, default=400)
    p.add_argument("--extra_feats", default="data/processed/pair_features.csv",
                   help="per-second pair geometry from script 20; '' disables")
    p.add_argument("--smooth", type=int, default=2,
                   help="rolling-mean predictions over +/-K windows before "
                        "thresholding (0 disables); transfers span several "
                        "windows, so this removes isolated false alarms")
    p.add_argument("--context", type=int, default=2,
                   help="use K windows either side (30 s each); 0 = single window")
    p.add_argument("--kfold", type=int, default=5)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--stratify_type", action="store_true", default=True,
                   help="balance vehicle TYPES across folds (default on)")
    p.add_argument("--no_stratify_type", dest="stratify_type",
                   action="store_false",
                   help="plain GroupKFold, as used in the earlier runs")
    main(p.parse_args())
