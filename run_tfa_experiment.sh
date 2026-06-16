#!/usr/bin/env bash
# GTCRN vs GTCRN+TFA ablation experiments on VoiceBank-DEMAND
#
# Usage:
#   chmod +x run_tfa_experiment.sh
#   ./run_tfa_experiment.sh
#
# Requirements: Python env with torch, pystoi, pesq (optional), dataset at
#   VoiceBank-DEMAND-16k/{train,test}

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ---------- configurable ----------
LOSS_MODE="${LOSS_MODE:-sisnr}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
EARLY_STOP="${EARLY_STOP:-10}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-50}"
LR="${LR:-1e-3}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-checkpoints/tfa_ablation}"
LOG_DIR="${LOG_DIR:-runs/tfa_ablation}"
# ----------------------------------

COMMON_ARGS=(
  --loss_mode "$LOSS_MODE"
  --batch_size "$BATCH_SIZE"
  --num_epochs "$NUM_EPOCHS"
  --learning_rate "$LR"
  --checkpoint_dir "$CHECKPOINT_DIR"
  --log_dir "$LOG_DIR"
  --val_max_samples "$VAL_MAX_SAMPLES"
  --early_stop_patience "$EARLY_STOP"
  --measure_rtf
)

echo "============================================"
echo " Experiment 1: GTCRN baseline (no TFA)"
echo "============================================"
python train_tfa.py "${COMMON_ARGS[@]}"

echo ""
echo "============================================"
echo " Experiment 2: GTCRN + TFA (reduction=4)"
echo "============================================"
python train_tfa.py "${COMMON_ARGS[@]}" --use_tfa --tfa_reduction 4

echo ""
echo "============================================"
echo " Experiment 3: GTCRN + TFA (reduction=8)"
echo "============================================"
python train_tfa.py "${COMMON_ARGS[@]}" --use_tfa --tfa_reduction 8

echo ""
echo "All ablation runs finished."
echo "Compare TensorBoard logs under: $LOG_DIR"
echo "Best checkpoints under:         $CHECKPOINT_DIR"
