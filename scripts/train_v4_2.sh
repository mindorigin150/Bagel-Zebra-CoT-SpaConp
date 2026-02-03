#!/bin/bash
#SBATCH --job-name=bagel-co3d-v4.2-train
#SBATCH --gres=gpu:8
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=1501454486@qq.com
#SBATCH --account=torch_pr_53_tandon_advanced
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

# 这个脚本设置 cot weight 为 0.001 ，探究是否是 cot weight 过大的原因

# --- 激活环境 ---
CONDA_PATH=$SCRATCH/miniconda3
source $CONDA_PATH/etc/profile.d/conda.sh
conda activate bagel


# --- 进入文件夹 ---
cd $SCRATCH/Bagel-Zebra-CoT-SpaConp


export HF_HOME=/dev/shm/
export PYTHONPATH=/scratch/by2593/Bagel-Zebra-CoT-SpaConp:$PYTHONPATH


# --- wandb 设置 ---
export WANDB_API_KEY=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
export WANDB_MODE=online
export WANDB_ENTITY=saberrr


NUM_NODES=1
NODE_RANK=0
MASTER_ADDR=localhost
MASTER_PORT=29500
NPROC_PER_NODE=8
MODEL_PATH=/scratch/by2593/hf_cache/hub/BAGEL-7B-MoT

# replace the variables with your own
torchrun \
  --nnodes=$NUM_NODES \
  --node_rank=$NODE_RANK \
  --nproc_per_node=$NPROC_PER_NODE \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  train/pretrain_unified_navit.py \
  --dataset_config_file ./data/configs/co3d_v4.yaml \
  --model_path $MODEL_PATH \
  --layer_module Qwen2MoTDecoderLayer \
  --max_latent_size 64 \
  --finetune_from_hf True \
  --auto_resume False \
  --resume_from $MODEL_PATH \
  --resume-model-only True \
  --finetune-from-ema False \
  --log_every 1 \
  --lr 2e-5 \
  --lr_scheduler cosine \
  --min_lr 1e-6 \
  --num_worker 8 \
  --expected_num_tokens 50000 \
  --max_num_tokens 50000 \
  --max_num_tokens_per_sample 50000 \
  --prefer_buffer_before 10000 \
  --num_shard=$NPROC_PER_NODE \
  --sharding_strategy="HYBRID_SHARD" \
  --wandb_project "spatial-consistency" \
  --wandb_name "h200-bagel-$(date +%Y%m%d_%H%M%S)" \
  --save_every 200 \
  --warmup_steps 50 \
  --total_steps 3000 \
  --results_dir results/ \
  --checkpoint_dir results/checkpoints_co3d_v4_2/ \
  --cpu_offload False \
  --cot_loss_weight 0.01


   # bash scripts/train_co3d.sh
