#!/usr/bin/env bash
# Multi-objective loss ablation on GTCRN (VoiceBank-DEMAND, 16 kHz)
#
# Covers three loss fusion modes (A/B/C) with optional PCGrad.
# Does NOT enable TFA; pair with run_tfa_experiment.sh for structure ablation.
#
# Usage:
#   chmod +x run_multitask_experiment.sh
#   ./run_multitask_experiment.sh
#
# Override defaults:
#   NUM_EPOCHS=30 ALPHA=0.2 ./run_multitask_experiment.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ---------- configurable ----------
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
EARLY_STOP="${EARLY_STOP:-10}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-50}"
LR="${LR:-1e-3}"
LOGVAR_LR="${LOGVAR_LR:-1e-3}"
ALPHA="${ALPHA:-0.3}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/multitask_ablation}"
LOG_DIR="${LOG_DIR:-runs/multitask_ablation}"
# ----------------------------------

COMMON_ARGS=(
  --batch_size "$BATCH_SIZE"
  --num_epochs "$NUM_EPOCHS"
  --learning_rate "$LR"
  --logvar_lr "$LOGVAR_LR"
  --checkpoint_dir "$CHECKPOINT_DIR"
  --log_dir "$LOG_DIR"
  --val_max_samples "$VAL_MAX_SAMPLES"
  --early_stop_patience "$EARLY_STOP"
  --measure_rtf
)

run_exp() {
  local tag="$1"
  shift
  echo ""
  echo "============================================"
  echo " ${tag}"
  echo "============================================"
  python train_tfa.py "${COMMON_ARGS[@]}" "$@"
}

echo "Multi-objective loss ablation"
echo "  checkpoint_dir: $CHECKPOINT_DIR"
echo "  log_dir:        $LOG_DIR"
echo "  epochs:         $NUM_EPOCHS (early_stop=$EARLY_STOP)"
echo "  alpha (mode B): $ALPHA"

# E1: Mode A — single-task SI-SNR baseline
run_exp "E1: Mode A (sisnr)" \
  --loss_mode sisnr

# E2: Mode B — fixed weight, alpha=0.3
run_exp "E2: Mode B (fixed, alpha=${ALPHA})" \
  --loss_mode fixed --alpha "$ALPHA"

# E3: Mode B + PCGrad
run_exp "E3: Mode B + PCGrad (alpha=${ALPHA})" \
  --loss_mode fixed --alpha "$ALPHA" --use_pcgrad

# E4: Mode C — uncertainty weighting
run_exp "E4: Mode C (uncertainty)" \
  --loss_mode uncertainty

# E5: Mode C + PCGrad
run_exp "E5: Mode C + PCGrad" \
  --loss_mode uncertainty --use_pcgrad

echo ""
echo "All multi-objective ablation runs finished."
echo "Logs:       $LOG_DIR"
echo "Checkpoints: $CHECKPOINT_DIR"
echo ""
echo "Analyze results:"
echo "  python analyze_experiments.py --log_dir $LOG_DIR --output results/multitask_summary.md"
