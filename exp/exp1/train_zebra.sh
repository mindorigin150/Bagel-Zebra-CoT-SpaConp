#!/bin/bash
#SBATCH --job-name=bagel-exp1
#SBATCH --gres=gpu:8
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=400GB
#SBATCH --time=24:00:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=1501454486@qq.com
#SBATCH --account=torch_pr_53_tandon_advanced
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err


# --- 激活环境 ---
CONDA_PATH=$SCRATCH/miniconda3
source $CONDA_PATH/etc/profile.d/conda.sh
conda activate bagel

python $SCRATCH/occupy.py

# --- 进入文件夹 ---
cd $SCRATCH/Bagel-Zebra-CoT-SpaConp-exp1


export HF_HOME=/dev/shm/
export PYTHONPATH=/scratch/by2593/Bagel-Zebra-CoT-SpaConp:$PYTHONPATH


# --- wandb 设置 ---
export WANDB_API_KEY=5f9eb48033a296787df7a7756f95005ef9c495ae
export WANDB_MODE=online
export WANDB_ENTITY=saberrr


NUM_NODES=1
NODE_RANK=0
MASTER_ADDR=localhost
MASTER_PORT=29500
NPROC_PER_NODE=8
MODEL_PATH=/scratch/by2593/hf_cache/hub/models--multimodal-reasoning-lab--Bagel-Zebra-CoT/snapshots/ebce32410ee2062d073feae484ea2c6c1515fba8


torchrun \
  --nnodes=$NUM_NODES \
  --node_rank=$NODE_RANK \
  --nproc_per_node=$NPROC_PER_NODE \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  train/pretrain_unified_navit.py \
  --dataset_config_file exp/exp1/config.yaml \
  --model_path $MODEL_PATH \
  --layer_module Qwen2MoTDecoderLayer \
  --max_latent_size 64 \
  --finetune_from_hf True \
  --auto_resume True \
  --resume-model-only True \
  --finetune-from-ema False \
  --log_every 1 \
  --lr 2e-5 \
  --lr_scheduler cosine \
  --min_lr 1e-6 \
  --num_worker 1 \
  --expected_num_tokens 50000 \
  --max_num_tokens 50000 \
  --max_num_tokens_per_sample 50000 \
  --prefer_buffer_before 10000 \
  --num_shard=$NPROC_PER_NODE \
  --sharding_strategy="HYBRID_SHARD" \
  --wandb_project "zebra-cot" \
  --wandb_name "h200-zebra-cot-exp1-$(date +%Y%m%d_%H%M%S)" \
  --save_every 100 \
  --warmup_steps 50 \
  --total_steps 5000 \
  --results_dir results/ \
  --checkpoint_dir results/checkpoints_zebra_co3d_v3_exp4_task1only/ \
  --cpu_offload True \
  --max_checkpoints 4 \
  --cot_loss_weight 0.1


   # bash scripts/train_zebra_co3d.sh

