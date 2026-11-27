#!/bin/bash
# ============================================================
# HarvestIntel — Full pipeline (in-field + activity recognition)
#
# Usage:
#   nohup bash run_pipeline.sh > logs/pipeline.log 2>&1 &
#   nohup bash run_pipeline.sh --skip-images > logs/pipeline.log 2>&1 &
#
# Steps:
#   1  → Load MAT files → df_full.pkl
#   1b → Build GPS window features → activity_features.csv
#   2  → Generate satellite images (skip with --skip-images)
#   5  → In-field/off-field classifier (GPS MLP)
#   8  → Activity recognition: 6 architectures GPS+Image multi-label
#   9  → Multi-label prediction examples table
# ============================================================
set -e

SKIP_IMAGES=0
[[ "$1" == "--skip-images" ]] && SKIP_IMAGES=1

# ── Conda ──────────────────────────────────────────────────
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate harvest_intel

mkdir -p logs data/processed data/images \
         outputs/checkpoints outputs/metrics outputs/plots

echo "======================================================"
echo "  HarvestIntel Pipeline — $(date)"
echo "  Env    : $CONDA_DEFAULT_ENV"
echo "  Python : $(python --version 2>&1)"
echo "  GPU    : $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")')"
echo "======================================================"

# ── STEP 1: Load MAT files ────────────────────────────────
echo ""
echo "━━━ STEP 1: Load and preprocess GPS data ━━━"
python scripts/01_load_and_preprocess.py 2>&1 | tee logs/step1.log
echo "✓ Step 1 done"

# ── STEP 1b: Build GPS window features ───────────────────
echo ""
echo "━━━ STEP 1b: Build GPS window features ━━━"
python scripts/01b_build_features.py 2>&1 | tee logs/step1b.log
echo "✓ Step 1b done"

# ── STEP 2: Satellite images ──────────────────────────────
if [[ $SKIP_IMAGES -eq 0 ]]; then
    echo ""
    echo "━━━ STEP 2: Generate satellite images (~27 min) ━━━"
    python scripts/02_generate_images.py 2>&1 | tee logs/step2.log
    echo "✓ Step 2 done"
else
    echo ""
    echo "━━━ STEP 2: Skipped (--skip-images) ━━━"
fi

# ── STEP 5: In-field / Off-field ─────────────────────────
echo ""
echo "━━━ STEP 5: In-field / Off-field classifier (GPS MLP) ━━━"
python scripts/05_train_infield_gps.py 2>&1 | tee logs/step5.log
echo "✓ Step 5 done"

# ── STEP 8: Activity recognition (GPS + Image, 6 archs) ──
echo ""
echo "━━━ STEP 8: Activity recognition — 6 architectures GPS+Image ━━━"
python scripts/08_train_multiarch.py --no_wandb --epochs 60 2>&1 | tee logs/step8.log
echo "✓ Step 8 done"

# ── STEP 9: Multi-label prediction examples ───────────────
echo ""
echo "━━━ STEP 9: Multi-label prediction examples ━━━"
python scripts/09_show_multilabel_examples.py 2>&1 | tee logs/step9.log
echo "✓ Step 9 done"

# ── Summary ───────────────────────────────────────────────
echo ""
echo "======================================================"
echo "  PIPELINE COMPLETE — $(date)"
echo "  Metrics : outputs/metrics/"
echo "  Plots   : outputs/plots/"
echo "  Logs    : logs/"
echo "======================================================"

python - <<'EOF'
import json, glob, os
print("\n  Results summary:")
for f in sorted(glob.glob("outputs/metrics/*.json")):
    name = os.path.basename(f).replace(".json","")
    try:
        m = json.load(open(f))
        acc = m.get("accuracy", m.get("test_accuracy", m.get("exact_match_pct", None)))
        f1  = m.get("f1_weighted", m.get("f1_samples", 0))
        if acc:
            print(f"    {name:<35}: Acc={float(acc):.2f}%  F1={float(f1):.4f}")
    except Exception:
        pass
EOF
