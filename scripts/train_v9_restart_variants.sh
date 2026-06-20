#!/bin/bash
set -euo pipefail

# Usage examples:
#   bash scripts/train_v9_restart_variants.sh spatial-heavy
#   bash scripts/train_v9_restart_variants.sh balanced-5way
#   bash scripts/train_v9_restart_variants.sh generation-heavy
#   bash scripts/train_v9_restart_variants.sh curriculum

VARIANT="${1:-balanced-5way}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"

run_cfg() {
  local cfg="$1"
  echo "[INFO] Launching config: $cfg"
  python launch.py "$cfg"
}

case "$VARIANT" in
  spatial-heavy)
    run_cfg "configs/experiments/v9/v9-restart-spatial-heavy-bagel.yaml"
    ;;
  balanced-5way)
    run_cfg "configs/experiments/v9/v9-restart-balanced-5way-bagel.yaml"
    ;;
  generation-heavy)
    run_cfg "configs/experiments/v9/v9-restart-generation-heavy-bagel.yaml"
    ;;
  curriculum)
    run_cfg "configs/experiments/v9/v9-restart-curriculum-stage1-bagel.yaml"
    run_cfg "configs/experiments/v9/v9-restart-curriculum-stage2-bagel.yaml"
    ;;
  *)
    echo "Unknown variant: $VARIANT"
    echo "Valid variants: spatial-heavy | balanced-5way | generation-heavy | curriculum"
    exit 1
    ;;
esac
