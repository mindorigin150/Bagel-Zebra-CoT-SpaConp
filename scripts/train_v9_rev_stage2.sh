#!/bin/bash
# ============================================================================
# v9-rev-stage2-reasoning-heavy 启动 / 断点续训 脚本
#
# 首次运行：从 v9/0003000_clean 加载权重（model only），重置 optimizer，
#           开始 4000 steps Stage-2 训练
# 断点续训：若 checkpoint_dir 已有 ckpt，auto_resume=true 自动接续，
#           直接重跑本脚本即可，无需任何参数改动
#
# 用法：
#   bash scripts/train_v9_rev_stage2.sh
#
# 数据配比：ThinkTrace 50% / Objaverse 30% / Edit 8% / T2I 7% / VLM 5%
# 起点 ckpt: results/checkpoints_v9-objaverse-64views-bagel/0003000_clean
# 目标 ckpt: results/checkpoints_v9-rev-stage2-reasoning-heavy-bagel/
# Wandb   : bagel_v9-rev-stage2-reasoning-heavy (project: spatial-consistency)
# ============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

# --- 激活 conda 环境 ---
CONDA_PATH="${SCRATCH:-/scratch/by2593}/miniconda3"
source "$CONDA_PATH/etc/profile.d/conda.sh"
conda activate bagel

# --- 环境变量 ---
export HF_HOME=/dev/shm/
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
export WANDB_API_KEY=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
export WANDB_ENTITY=saberrr
export WANDB_MODE="${WANDB_MODE:-online}"

# 允许 PyTorch 动态扩展 CUDA 显存分配（缓解 OOM）
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[INFO] Launching v9-rev-stage2-reasoning-heavy-bagel ..."
echo "[INFO] ROOT_DIR: $ROOT_DIR"
echo "[INFO] CONDA env: $(conda info --envs | grep '*' | awk '{print $1}')"

python launch.py configs/experiments/v9/v9-rev-stage2-reasoning-heavy-bagel.yaml
