#!/usr/bin/env bash
# Full ablation pipeline: multi-objective loss + TFA structure + analysis
#
# Usage:
#   chmod +x run_all_ablation.sh
#   ./run_all_ablation.sh
#
# Quick smoke test (few epochs):
#   NUM_EPOCHS=5 EARLY_STOP=3 ./run_all_ablation.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

NUM_EPOCHS="${NUM_EPOCHS:-50}"
EARLY_STOP="${EARLY_STOP:-10}"

echo "========== Phase 1: Multi-objective loss ablation =========="
NUM_EPOCHS="$NUM_EPOCHS" EARLY_STOP="$EARLY_STOP" ./run_multitask_experiment.sh

echo ""
echo "========== Phase 2: TFA structure ablation =========="
NUM_EPOCHS="$NUM_EPOCHS" EARLY_STOP="$EARLY_STOP" LOSS_MODE=sisnr ./run_tfa_experiment.sh

echo ""
echo "========== Phase 3: Aggregate results =========="
python analyze_experiments.py \
  --log_dirs runs/multitask_ablation runs/tfa_ablation \
  --output results/full_ablation_summary.md \
  --csv results/full_ablation_summary.csv \
  --use_manual_fallback

echo ""
echo "Done. See results/full_ablation_summary.md"
