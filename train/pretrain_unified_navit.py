# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import functools
import os
import random
import shutil
import wandb
import yaml
from copy import deepcopy
from dataclasses import dataclass, field
from time import time

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.utils.data import DataLoader
from transformers import HfArgumentParser, set_seed
from transformers.optimization import (
    get_constant_schedule_with_warmup,
    get_cosine_with_min_lr_schedule_with_warmup,
)

from data.dataset_base import DataConfig, PackedDataset, collate_wrapper
from data.data_utils import add_special_tokens
from modeling.autoencoder import load_ae
from modeling.bagel import (
    BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM, SiglipVisionConfig, SiglipVisionModel
)
from modeling.qwen2 import Qwen2Tokenizer
from train.train_utils import create_logger, get_latest_ckpt, param_grad_norm
from train.fsdp_utils import (
    FSDPCheckpoint, FSDPConfig, grad_checkpoint_check_fn, fsdp_wrapper,
    fsdp_ema_setup, fsdp_ema_update,
)
import json as _json
from train.losses.smoothap_loss import compute_temperature as _smoothap_temperature
from train.eval_bench import (
    load_bench_config,
    populate_ckpt_for_bench,
    run_external_benchmarks,
    write_bench_marker,
    maybe_resume_missing_bench,
)


@dataclass
class ModelArguments:
    model_path: str = field(
        default="hf/BAGEL-7B-MoT",
        metadata={"help": "Path of the pretrained BAGEL model."}
    )
    llm_path: str = field(
        default="hf/Qwen2.5-0.5B-Instruct/",
        metadata={"help": "Path or HuggingFace repo ID of the pretrained Qwen2-style language model."}
    )
    llm_qk_norm: bool = field(
        default=True,
        metadata={"help": "Enable QK LayerNorm (qk_norm) inside the attention blocks."}
    )
    tie_word_embeddings: bool = field(
        default=False,
        metadata={"help": "Share input and output word embeddings (tied embeddings)."}
    )
    layer_module: str = field(
        default="Qwen2MoTDecoderLayer",
        metadata={"help": "Python class name of the decoder layer to instantiate."}
    )
    vae_path: str = field(
        default="flux/vae/ae.safetensors",
        metadata={"help": "Path to the pretrained VAE checkpoint for latent-space image generation."}
    )
    vit_path: str = field(
        default="hf/siglip-so400m-14-980-flash-attn2-navit/",
        metadata={"help": "Path or repo ID of the SigLIP Vision Transformer used for image understanding."}
    )
    max_latent_size: int = field(
        default=32,
        metadata={"help": "Maximum latent grid size (patches per side) for the VAE latent tensor."}
    )
    latent_patch_size: int = field(
        default=2,
        metadata={"help": "Spatial size (in VAE pixels) covered by each latent patch."}
    )
    vit_patch_size: int = field(
        default=14,
        metadata={"help": "Patch size (pixels) for the Vision Transformer encoder."}
    )
    vit_max_num_patch_per_side: int = field(
        default=70,
        metadata={"help": "Maximum number of ViT patches along one image side after cropping / resize."}
    )
    connector_act: str = field(
        default="gelu_pytorch_tanh",
        metadata={"help": "Activation function used in the latent-to-text connector MLP."}
    )
    interpolate_pos: bool = field(
        default=False,
        metadata={"help": "Interpolate positional embeddings when image resolution differs from pre-training."}
    )
    vit_select_layer: int = field(
        default=-2,
        metadata={"help": "Which hidden layer of the ViT to take as the visual feature (negative = from the end)."}
    )
    vit_rope: bool = field(
        default=False,
        metadata={"help": "Replace ViT positional encodings with RoPE."}
    )
    gen_descriptor_head_type: str = field(
        default="conv",
        metadata={"help": "Generation-side descriptor head: conv or hybrid_attn."}
    )
    gen_descriptor_num_heads: int = field(
        default=8,
        metadata={"help": "Number of attention heads for the hybrid generation descriptor head."}
    )
    gen_descriptor_num_blocks: int = field(
        default=1,
        metadata={"help": "Number of self-attention blocks in the hybrid generation descriptor head."}
    )
    gen_descriptor_mlp_ratio: float = field(
        default=2.0,
        metadata={"help": "MLP expansion ratio for the hybrid generation descriptor head."}
    )

    text_cond_dropout_prob: float = field(
        default=0.1,
        metadata={"help": "Probability of dropping text embeddings during training."}
    )
    vae_cond_dropout_prob: float = field(
        default=0.3,
        metadata={"help": "Probability of dropping VAE latent inputs during training."}
    )
    vit_cond_dropout_prob: float = field(
        default=0.3,
        metadata={"help": "Probability of dropping ViT visual features during training."}
    )



@dataclass
class DataArguments:
    dataset_config_file: str = field(
        default="data/configs/example.yaml",
        metadata={"help": "YAML file specifying dataset groups, weights, and preprocessing rules."}
    )
    prefetch_factor: int = field(
        default=2,
        metadata={"help": "How many batches each DataLoader worker pre-loads in advance."}
    )
    num_workers: int = field(
        default=4,
        metadata={"help": "Number of background workers for the PyTorch DataLoader."}
    )
    max_num_tokens_per_sample: int = field(
        default=16384,
        metadata={"help": "Maximum tokens allowed in one raw sample; longer samples are skipped."}
    )
    max_num_tokens: int = field(
        default=36864,
        metadata={"help": "Hard limit on tokens in a packed batch; flush if adding a sample would exceed it."}
    )
    prefer_buffer_before: int = field(
        default=16384,
        metadata={"help": "While batch length is below this, pop from the overflow buffer before new sampling."}
    )
    max_buffer_size: int = field(
        default=50,
        metadata={"help": "Maximum number of oversized samples kept in the overflow buffer."}
    )
    data_seed: int = field(
        default=42,
        metadata={"help": "Seed used when shuffling / sampling data shards to ensure reproducibility."}
    )
    val_split_ratio: float = field(
        default=0.0,
        metadata={"help": "Fraction of data reserved for validation (0 = disabled). E.g. 0.05 = 5%."}
    )


@dataclass
class TrainingArguments:
    # --- modality switches ---
    visual_gen: bool = field(
        default=True,
        metadata={"help": "Train image generation branch."}
    )
    visual_und: bool = field(
        default=True,
        metadata={"help": "Train image understanding branch."}
    )

    # --- bookkeeping & logging ---
    results_dir: str = field(
        default="results",
        metadata={"help": "Root directory for logs."}
    )
    checkpoint_dir: str = field(
        default="results/checkpoints",
        metadata={"help": "Root directory for model checkpoints."}
    )
    wandb_project: str = field(
        default="bagel",
        metadata={"help": "Weights & Biases project name."}
    )
    wandb_name: str = field(
        default="run",
        metadata={"help": "Name shown in the Weights & Biases UI for this run."}
    )
    wandb_runid: str = field(
        default="0",
        metadata={"help": "Unique identifier to resume a previous W&B run, if desired."}
    )
    wandb_resume: str = field(
        default="allow",
        metadata={"help": "W&B resume mode: 'allow', 'must', or 'never'."}
    )
    wandb_offline: bool = field(
        default=True,
        metadata={"help": "Run W&B in offline mode (logs locally, sync later)."}
    )

    # --- reproducibility & resume ---
    global_seed: int = field(
        default=4396,
        metadata={"help": "Base random seed; actual seed is offset by rank for DDP."}
    )
    auto_resume: bool = field(
        default=False,
        metadata={"help": "Automatically pick up the latest checkpoint found in checkpoint_dir."}
    )
    resume_from: str = field(
        default=None,
        metadata={"help": "Explicit checkpoint path to resume from (overrides auto_resume)." }
    )
    resume_model_only: bool = field(
        default=False,
        metadata={"help": "Load only model weights, ignoring optimizer/scheduler states."}
    )
    finetune_from_ema: bool = field(
        default=False,
        metadata={"help": "When resume_model_only=True, load the EMA (exponential moving average) weights instead of raw weights."}
    )
    finetune_from_hf: bool = field(
        default=False,
        metadata={"help": "Whether finetune from HugginFace model."}
    )

    # --- reporting frequency ---
    log_every: int = field(
        default=10,
        metadata={"help": "Print / log every N training steps."}
    )
    save_every: int = field(
        default=2000,
        metadata={"help": "Save a checkpoint every N training steps."}
    )
    max_checkpoints: int = field(
        default=2,
        metadata={"help": "Maximum number of checkpoints to keep. Older checkpoints will be deleted."}
    )
    total_steps: int = field(
        default=20000,
        metadata={"help": "Total number of optimizer steps to train for."}
    )
    stop_at_step: int = field(
        default=None,
        metadata={"help": "Stop training at this step (for early stopping without changing LR schedule). If None, trains until total_steps."}
    )
    eval_every: int = field(
        default=0,
        metadata={"help": "Run validation every N steps (0 = disabled)."}
    )
    eval_steps: int = field(
        default=10,
        metadata={"help": "Number of packed batches per validation round."}
    )
    save_best_eval: bool = field(
        default=True,
        metadata={"help": "Save checkpoint to checkpoint_dir/best/ when val loss reaches a new low."}
    )

    # --- optimization & scheduler ---
    warmup_steps: int = field(
        default=2000,
        metadata={"help": "Linear warm-up steps before applying the main LR schedule."}
    )
    lr_scheduler: str = field(
        default="constant",
        metadata={"help": "Type of LR schedule: 'constant' or 'cosine'."}
    )
    lr: float = field(
        default=1e-4,
        metadata={"help": "Peak learning rate after warm-up."}
    )
    min_lr: float = field(
        default=1e-7,
        metadata={"help": "Minimum learning rate for cosine schedule (ignored for constant)."}
    )
    beta1: float = field(
        default=0.9,
        metadata={"help": "AdamW β₁ coefficient."}
    )
    beta2: float = field(
        default=0.95,
        metadata={"help": "AdamW β₂ coefficient."}
    )
    eps: float = field(
        default=1e-8,
        metadata={"help": "AdamW ε for numerical stability."}
    )
    weight_decay: float = field(
        default=0.0,
        metadata={"help": "AdamW weight decay coefficient."}
    )
    ema: float = field(
        default=0.9999,
        metadata={"help": "Decay rate for the exponential moving average of model weights."}
    )
    enable_ema: bool = field(
        default=True,
        metadata={"help": "Enable exponential moving average of model weights."}
    )
    max_grad_norm: int = field(
        default=1.0,
        metadata={"help": "Gradient clipping threshold (L2 norm)."}
    )
    timestep_shift: float = field(
        default=1.0,
        metadata={"help": "Shift applied to diffusion timestep indices (for latent prediction)."}
    )
    mse_weight: float = field(
        default=1.0,
        metadata={"help": "(DEPRECATED — use loss.mse.weight in YAML config) Scaling factor for the image-reconstruction MSE loss term."}
    )
    ce_weight: float = field(
        default=1.0,
        metadata={"help": "(DEPRECATED — use loss.cross_entropy.weight in YAML config) Scaling factor for the language cross-entropy loss term."}
    )
    ce_loss_reweighting: bool = field(
        default=False,
        metadata={"help": "(DEPRECATED — use loss.cross_entropy.reweighting in YAML config) Reweight CE loss by token importance."}
    )
    cot_loss_weight: float = field(
        default=1.0,
        metadata={"help": "(DEPRECATED — use loss.cross_entropy.cot_loss_weight in YAML config) Weight for CoT (think) tokens in CE loss."}
    )
    expected_num_tokens: int = field(
        default=32768,
        metadata={"help": "Soft target token count; yield the batch once it reaches or exceeds this size."}
    )

    # --- distributed training / FSDP ---
    num_replicate: int = field(
        default=1,
        metadata={"help": "Number of model replicas per GPU rank for tensor parallelism."}
    )
    num_shard: int = field(
        default=8,
        metadata={"help": "Number of parameter shards when using FSDP HYBRID_SHARD."}
    )
    sharding_strategy: str = field(
        default="HYBRID_SHARD",
        metadata={"help": "FSDP sharding strategy: FULL_SHARD, SHARD_GRAD_OP, HYBRID_SHARD, etc."}
    )
    backward_prefetch: str = field(
        default="BACKWARD_PRE",
        metadata={"help": "FSDP backward prefetch strategy (BACKWARD_PRE or NO_PREFETCH)."}
    )
    cpu_offload: bool = field(
        default=False,
        metadata={"help": "Enable FSDP parameter offload to CPU."}
    )

    # --- module freezing ---
    freeze_llm: bool = field(
        default=False,
        metadata={"help": "Keep language-model weights fixed (no gradient updates)."}
    )
    freeze_vit: bool = field(
        default=False,
        metadata={"help": "Keep ViT weights fixed during training."}
    )
    freeze_vae: bool = field(
        default=True,
        metadata={"help": "Keep VAE weights fixed; only predict latents, don't fine-tune encoder/decoder."}
    )
    freeze_und: bool = field(
        default=False,
        metadata={"help": "Freeze the visual understanding connector layers."}
    )
    copy_init_moe: bool = field(
        default=True,
        metadata={"help": "Duplicate initial MoE experts so each has identical initialisation."}
    )
    use_flex: bool = field(
        default=False,
        metadata={"help": "Enable FLEX (flash-ext friendly) packing algorithm for sequence data."}
    )

    # --- SmoothAP / LoRA ---
    lora_r: int = field(
        default=4,
        metadata={"help": "LoRA rank for SigLIP finetuning (used when SmoothAP is enabled)."}
    )
    lora_num_layers: int = field(
        default=4,
        metadata={"help": "Number of last ViT layers to apply LoRA."}
    )


@torch.no_grad()
def evaluate(fsdp_model, val_iter, val_loader, eval_steps, vae_model,
             training_args, loss_config, device):
    """Run validation and return average metrics + total loss.

    NOTE: We intentionally keep the model in training mode during evaluation.
    Switching to eval mode sets self.training=False, which causes forward() to
    route to forward_inference() with an incompatible parameter signature.
    This is safe because: @torch.no_grad() already disables gradient computation,
    the model uses RMSNorm (no train/eval behavior difference), and dropout
    impact is negligible for validation loss as a relative metric.
    """
    total_metrics = {}
    total_loss_sum = 0.0
    n = 0
    world_size = dist.get_world_size()

    _eval_cfg = loss_config

    for _ in range(eval_steps):
        try:
            data = next(val_iter)
        except StopIteration:
            val_iter = iter(val_loader)
            data = next(val_iter)

        data = data.cuda(device).to_dict()
        ce_loss_weights = data.pop('ce_loss_weights', None)
        smoothap_pairs = data.pop('smoothap_pairs', None)
        gen_smoothap_pairs = data.pop('gen_smoothap_pairs', None)
        data.pop('packed_pose_indexes', None)
        data.pop('packed_pose_tensors', None)
        data.pop('batch_data_indexes', None)

        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            if training_args.visual_gen:
                data['padded_latent'] = vae_model.encode(data.pop('padded_images'))
            loss_dict = fsdp_model(
                **data,
                smoothap_pairs=smoothap_pairs,
                gen_smoothap_pairs=gen_smoothap_pairs,
                loss_config=_eval_cfg,
            )

        # Inline loss normalization (same as training loop)
        step_loss = torch.tensor(0.0, device=device)
        step_log = {}

        if loss_dict["ce"] is not None:
            total_ce_tokens = torch.tensor(len(data['ce_loss_indexes']), device=device)
            dist.all_reduce(total_ce_tokens, op=dist.ReduceOp.SUM)
            ce_loss = loss_dict["ce"].sum() * world_size / total_ce_tokens
            step_loss = step_loss + _eval_cfg.get("cross_entropy", {}).get("weight", 1.0) * ce_loss
            step_log["cross_entropy"] = ce_loss.item()

        if loss_dict["mse"] is not None:
            total_mse_tokens = torch.tensor(len(data['mse_loss_indexes']), device=device)
            dist.all_reduce(total_mse_tokens, op=dist.ReduceOp.SUM)
            mse_loss = loss_dict["mse"].mean(dim=-1).sum() * world_size / total_mse_tokens
            step_loss = step_loss + _eval_cfg.get("mse", {}).get("weight", 1.0) * mse_loss
            step_log["mse"] = mse_loss.item()

        if loss_dict.get("smoothap") is not None:
            step_loss = step_loss + _eval_cfg.get("smoothap", {}).get("weight", 1.0) * loss_dict["smoothap"]
            step_log["smoothap"] = loss_dict["smoothap"].item()

        if loss_dict.get("gen_smoothap") is not None:
            step_loss = step_loss + _eval_cfg.get("gen_smoothap", {}).get("weight", 1.0) * loss_dict["gen_smoothap"]
            step_log["gen_smoothap"] = loss_dict["gen_smoothap"].item()

        total_loss_sum += step_loss.item()
        for key, value in step_log.items():
            total_metrics[key] = total_metrics.get(key, 0.0) + value
        n += 1

    # Average and all_reduce across ranks
    val_log = {}
    for key, total in total_metrics.items():
        avg = torch.tensor(total / max(n, 1), device=device)
        dist.all_reduce(avg, op=dist.ReduceOp.SUM)
        val_log[f"val_{key}"] = avg.item() / world_size

    val_total_loss = torch.tensor(total_loss_sum / max(n, 1), device=device)
    dist.all_reduce(val_total_loss, op=dist.ReduceOp.SUM)
    val_total_loss = val_total_loss.item() / world_size
    val_log["val_total_loss"] = val_total_loss

    return val_log, val_total_loss, val_iter


class _FixedEvalRNGContext:
    """Temporarily reset all relevant RNG sources without perturbing training RNG."""

    def __init__(self, seed: int, device: int):
        self.seed = int(seed)
        self.device = device
        self.python_state = None
        self.numpy_state = None
        self.torch_state = None
        self.cuda_state = None
        self.cudnn_deterministic = None
        self.cudnn_benchmark = None

    def __enter__(self):
        self.python_state = random.getstate()
        self.numpy_state = np.random.get_state()
        self.torch_state = torch.get_rng_state()
        self.cuda_state = torch.cuda.get_rng_state(self.device)
        self.cudnn_deterministic = torch.backends.cudnn.deterministic
        self.cudnn_benchmark = torch.backends.cudnn.benchmark

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        random.setstate(self.python_state)
        np.random.set_state(self.numpy_state)
        torch.set_rng_state(self.torch_state)
        torch.cuda.set_rng_state(self.cuda_state, device=self.device)
        torch.backends.cudnn.deterministic = self.cudnn_deterministic
        torch.backends.cudnn.benchmark = self.cudnn_benchmark
        return False


@torch.no_grad()
def evaluate_fixed_sample(fsdp_model, fixed_iter, fixed_loader, vae_model,
                          training_args, loss_config, device, debug_eval_cfg):
    """Run one deterministic debug-eval batch and return scalar metrics."""
    world_size = dist.get_world_size()
    fixed_seed = int(debug_eval_cfg.get("seed", debug_eval_cfg.get("data_seed", 0)))

    with _FixedEvalRNGContext(seed=fixed_seed, device=device):
        fixed_iter = iter(fixed_loader)
        data = next(fixed_iter)

        data = data.cuda(device).to_dict()
        ce_loss_weights = data.pop('ce_loss_weights', None)
        smoothap_pairs = data.pop('smoothap_pairs', None)
        gen_smoothap_pairs = data.pop('gen_smoothap_pairs', None)
        data.pop('packed_pose_indexes', None)
        data.pop('packed_pose_tensors', None)
        data.pop('batch_data_indexes', None)

        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            if training_args.visual_gen:
                data['padded_latent'] = vae_model.encode(data.pop('padded_images'), sample=False)
            loss_dict = fsdp_model(
                **data,
                smoothap_pairs=smoothap_pairs,
                gen_smoothap_pairs=gen_smoothap_pairs,
                loss_config=loss_config,
            )

    fixed_log = {}
    total_loss = torch.tensor(0.0, device=device)

    if loss_dict["ce"] is not None:
        total_ce_tokens = torch.tensor(len(data['ce_loss_indexes']), device=device)
        dist.all_reduce(total_ce_tokens, op=dist.ReduceOp.SUM)
        ce_loss = loss_dict["ce"].sum() * world_size / total_ce_tokens
        total_loss = total_loss + loss_config.get("cross_entropy", {}).get("weight", 1.0) * ce_loss
        fixed_log["eval_fixed/ce"] = ce_loss

    if loss_dict["mse"] is not None:
        total_mse_tokens = torch.tensor(len(data['mse_loss_indexes']), device=device)
        dist.all_reduce(total_mse_tokens, op=dist.ReduceOp.SUM)
        mse_loss = loss_dict["mse"].mean(dim=-1).sum() * world_size / total_mse_tokens
        total_loss = total_loss + loss_config.get("mse", {}).get("weight", 1.0) * mse_loss
        fixed_log["eval_fixed/mse"] = mse_loss

    if loss_dict.get("smoothap") is not None:
        total_loss = total_loss + loss_config.get("smoothap", {}).get("weight", 1.0) * loss_dict["smoothap"]
        fixed_log["eval_fixed/smoothap"] = loss_dict["smoothap"]

    if loss_dict.get("gen_smoothap") is not None:
        total_loss = total_loss + loss_config.get("gen_smoothap", {}).get("weight", 1.0) * loss_dict["gen_smoothap"]
        fixed_log["eval_fixed/gen_smoothap"] = loss_dict["gen_smoothap"]

    fixed_log["eval_fixed/total_loss"] = total_loss

    _gs_stats = loss_dict.get("_gen_smoothap_sim_stats")
    if _gs_stats is not None:
        fixed_log["eval_fixed/gen_smoothap/pos_sim"] = torch.tensor(_gs_stats["pos_sim"], device=device)
        fixed_log["eval_fixed/gen_smoothap/neg_sim"] = torch.tensor(_gs_stats["neg_sim"], device=device)
        if "hardest_neg_sim" in _gs_stats:
            fixed_log["eval_fixed/gen_smoothap/hardest_neg_sim"] = torch.tensor(_gs_stats["hardest_neg_sim"], device=device)
            fixed_log["eval_fixed/gen_smoothap/hardest_gap"] = torch.tensor(
                _gs_stats["pos_sim"] - _gs_stats["hardest_neg_sim"], device=device
            )
        fixed_log["eval_fixed/gen_smoothap/gap"] = torch.tensor(
            _gs_stats["pos_sim"] - _gs_stats["neg_sim"], device=device
        )

    _gs_ap = loss_dict.get("_gen_smoothap_ap_loss")
    if _gs_ap is not None:
        fixed_log["eval_fixed/gen_smoothap/ap_loss"] = _gs_ap
    _gs_pos_reg = loss_dict.get("_gen_smoothap_pos_reg")
    if _gs_pos_reg is not None:
        fixed_log["eval_fixed/gen_smoothap/pos_reg"] = _gs_pos_reg
    _gs_infonce = loss_dict.get("_gen_smoothap_infonce_loss")
    if _gs_infonce is not None:
        fixed_log["eval_fixed/gen_smoothap/infonce_loss"] = _gs_infonce

    reduced_log = {}
    for key, value in fixed_log.items():
        avg = value.detach().float()
        dist.all_reduce(avg, op=dist.ReduceOp.SUM)
        reduced_log[key] = avg.item() / world_size

    return reduced_log, fixed_iter


def main():
    assert torch.cuda.is_available()
    dist.init_process_group("nccl")
    device = dist.get_rank() % torch.cuda.device_count()
    torch.cuda.set_device(device)

    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Setup logging:
    if dist.get_rank() == 0:
        os.makedirs(training_args.results_dir, exist_ok=True)
        os.makedirs(training_args.checkpoint_dir, exist_ok=True)
        logger = create_logger(training_args.results_dir, dist.get_rank())
        wandb.init(
            project=training_args.wandb_project, 
            id=f"{training_args.wandb_name}-run{training_args.wandb_runid}", 
            name=training_args.wandb_name, 
            resume=training_args.wandb_resume,
            mode="offline" if training_args.wandb_offline else "online"
        )
        wandb.config.update(training_args, allow_val_change=True)
        wandb.config.update(model_args, allow_val_change=True)
        wandb.config.update(data_args, allow_val_change=True)
    else:
        logger = create_logger(None, dist.get_rank())
    dist.barrier()
    logger.info(f'Training arguments {training_args}')
    logger.info(f'Model arguments {model_args}')
    logger.info(f'Data arguments {data_args}')

    # prepare auto resume logic:
    if training_args.auto_resume:
        resume_from = get_latest_ckpt(training_args.checkpoint_dir)
        if resume_from is None:
            resume_from = training_args.resume_from
            resume_model_only = training_args.resume_model_only
            if resume_model_only:
                finetune_from_ema = training_args.finetune_from_ema
            else:
                finetune_from_ema = False
        else:
            resume_model_only = False
            finetune_from_ema = False
    else:
        resume_from = training_args.resume_from
        resume_model_only = training_args.resume_model_only
        if resume_model_only:
            finetune_from_ema = training_args.finetune_from_ema
        else:
            finetune_from_ema = False

    # Set seed:
    seed = training_args.global_seed * dist.get_world_size() + dist.get_rank()
    set_seed(seed)

    # Setup model:
    if training_args.finetune_from_hf:
        llm_config = Qwen2Config.from_json_file(os.path.join(model_args.model_path, "llm_config.json"))
    else:
        llm_config = Qwen2Config.from_pretrained(model_args.llm_path)
    llm_config.layer_module = model_args.layer_module
    llm_config.qk_norm = model_args.llm_qk_norm
    llm_config.tie_word_embeddings = model_args.tie_word_embeddings
    llm_config.freeze_und = training_args.freeze_und
    if training_args.finetune_from_hf:
        language_model = Qwen2ForCausalLM(llm_config)
    else:
        language_model = Qwen2ForCausalLM.from_pretrained(model_args.llm_path, config=llm_config)
    if training_args.copy_init_moe:
        language_model.init_moe()

    if training_args.visual_und:  
        if training_args.finetune_from_hf:
            vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_args.model_path, "vit_config.json"))
        else:
            vit_config = SiglipVisionConfig.from_pretrained(model_args.vit_path)
        vit_config.num_hidden_layers = vit_config.num_hidden_layers + 1 + model_args.vit_select_layer
        vit_config.rope = model_args.vit_rope
        if training_args.finetune_from_hf:
            vit_model = SiglipVisionModel(vit_config)
        else:
            vit_model = SiglipVisionModel.from_pretrained(model_args.vit_path, config=vit_config)

    if training_args.visual_gen:
        vae_model, vae_config = load_ae(
            local_path=os.path.join(model_args.model_path, "ae.safetensors") 
            if training_args.finetune_from_hf else model_args.vae_path
        )

    config = BagelConfig(
        visual_gen=training_args.visual_gen,
        visual_und=training_args.visual_und,
        llm_config=llm_config, 
        vit_config=vit_config if training_args.visual_und else None,
        vae_config=vae_config if training_args.visual_gen else None,
        latent_patch_size=model_args.latent_patch_size,
        max_latent_size=model_args.max_latent_size,
        vit_max_num_patch_per_side=model_args.vit_max_num_patch_per_side,
        connector_act=model_args.connector_act,
        interpolate_pos=model_args.interpolate_pos,
        timestep_shift=training_args.timestep_shift,
        gen_descriptor_head_type=model_args.gen_descriptor_head_type,
        gen_descriptor_num_heads=model_args.gen_descriptor_num_heads,
        gen_descriptor_num_blocks=model_args.gen_descriptor_num_blocks,
        gen_descriptor_mlp_ratio=model_args.gen_descriptor_mlp_ratio,
    )
    model = Bagel(
        language_model, 
        vit_model if training_args.visual_und else None, 
        config
    )

    if training_args.visual_und:
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config)

    # Setup tokenizer for model:
    tokenizer = Qwen2Tokenizer.from_pretrained(model_args.model_path if training_args.finetune_from_hf else model_args.llm_path)
    tokenizer, new_token_ids, num_new_tokens = add_special_tokens(tokenizer)
    if num_new_tokens > 0:
        model.language_model.resize_token_embeddings(len(tokenizer))
        model.config.llm_config.vocab_size = len(tokenizer)
        model.language_model.config.vocab_size = len(tokenizer)

    # maybe freeze something:
    if training_args.freeze_vae and training_args.visual_gen:
        for param in vae_model.parameters():
            param.requires_grad = False
    if training_args.freeze_llm:
        model.language_model.eval()
        for param in model.language_model.parameters():
            param.requires_grad = False
    if training_args.freeze_vit and training_args.visual_und:
        model.vit_model.eval()
        for param in model.vit_model.parameters():
            param.requires_grad = False

    # Apply LoRA to SigLIP if SmoothAP is enabled in the loss config
    _loss_cfg_str = os.environ.get("LOSS_CONFIG")
    _smoothap_enabled = False
    if _loss_cfg_str:
        _loss_cfg = _json.loads(_loss_cfg_str)
        _smoothap_enabled = "smoothap" in _loss_cfg and _loss_cfg["smoothap"].get("enabled", False)

    if _smoothap_enabled and training_args.freeze_vit and training_args.visual_und:
        from modeling.bagel.lora_siglip import apply_lora_to_siglip
        apply_lora_to_siglip(model.vit_model, r=training_args.lora_r, num_layers=training_args.lora_num_layers)
        logger.info(f"Applied LoRA (r={training_args.lora_r}) to last {training_args.lora_num_layers} SigLIP layers")

    # Setup FSDP and load pretrained model:
    fsdp_config = FSDPConfig(
        sharding_strategy=training_args.sharding_strategy,
        backward_prefetch=training_args.backward_prefetch,
        cpu_offload=training_args.cpu_offload,
        num_replicate=training_args.num_replicate,
        num_shard=training_args.num_shard,
    )
    ema_model = deepcopy(model) if training_args.enable_ema else None
    model, ema_model = FSDPCheckpoint.try_load_ckpt(
        resume_from, logger, model, ema_model, resume_from_ema=finetune_from_ema
    )

    ema_model = fsdp_ema_setup(ema_model, fsdp_config) if training_args.enable_ema and ema_model is not None else None
    fsdp_model = fsdp_wrapper(model, fsdp_config)
    apply_activation_checkpointing(
        fsdp_model, 
        checkpoint_wrapper_fn=functools.partial(
            checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT
        ), 
        check_fn=grad_checkpoint_check_fn
    )

    if dist.get_rank() == 0:
        print(fsdp_model)
        for name, param in model.named_parameters():
            print(name, param.requires_grad)

    # Setup optimizer and scheduler
    optimizer = torch.optim.AdamW(
        fsdp_model.parameters(), 
        lr=training_args.lr, 
        betas=(training_args.beta1, training_args.beta2), 
        eps=training_args.eps, 
        weight_decay=training_args.weight_decay
    )
    if training_args.lr_scheduler == 'cosine':
        scheduler = get_cosine_with_min_lr_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=training_args.warmup_steps,
            num_training_steps=training_args.total_steps,
            min_lr=training_args.min_lr,
        )
    elif training_args.lr_scheduler == 'constant':
        scheduler = get_constant_schedule_with_warmup(
            optimizer=optimizer, num_warmup_steps=training_args.warmup_steps
        )
    else:
        raise ValueError

    # maybe resume optimizer, scheduler, and train_steps
    if resume_model_only:
        train_step = 0
        data_status = None
    else:
        optimizer, scheduler, train_step, data_status = FSDPCheckpoint.try_load_train_state(
            resume_from, optimizer, scheduler, fsdp_config, 
        )

    # Setup packed dataloader
    with open(data_args.dataset_config_file, "r") as stream:
        dataset_meta = yaml.safe_load(stream)
    print(dataset_meta)
    dataset_config = DataConfig(grouped_datasets=dataset_meta)
    if training_args.visual_und:
        dataset_config.vit_patch_size = model_args.vit_patch_size
        dataset_config.max_num_patch_per_side = model_args.vit_max_num_patch_per_side
    if training_args.visual_gen:
        vae_image_downsample = model_args.latent_patch_size * vae_config.downsample
        dataset_config.vae_image_downsample = vae_image_downsample
        dataset_config.max_latent_size = model_args.max_latent_size
        dataset_config.text_cond_dropout_prob = model_args.text_cond_dropout_prob
        dataset_config.vae_cond_dropout_prob = model_args.vae_cond_dropout_prob
        dataset_config.vit_cond_dropout_prob = model_args.vit_cond_dropout_prob
    # Pass cot_loss_weight to dataset config (read from LOSS_CONFIG)
    _loss_cfg_str = os.environ.get("LOSS_CONFIG")
    if _loss_cfg_str:
        _loss_cfg = _json.loads(_loss_cfg_str)
        _ce_cfg = _loss_cfg.get("cross_entropy", {})
        dataset_config.cot_loss_weight = _ce_cfg.get("cot_loss_weight", 1.0)
    else:
        dataset_config.cot_loss_weight = 1.0
    train_dataset = PackedDataset(
        dataset_config,
        tokenizer=tokenizer,
        special_tokens=new_token_ids,
        local_rank=dist.get_rank(),
        world_size=dist.get_world_size(),
        num_workers=data_args.num_workers,
        expected_num_tokens=training_args.expected_num_tokens,
        max_num_tokens_per_sample=data_args.max_num_tokens_per_sample,
        max_num_tokens=data_args.max_num_tokens,
        max_buffer_size=data_args.max_buffer_size,
        prefer_buffer_before=data_args.prefer_buffer_before,
        interpolate_pos=model_args.interpolate_pos,
        use_flex=training_args.use_flex,
        data_status=data_status,
        split="train",
        val_split_ratio=data_args.val_split_ratio,
    )
    train_dataset.set_epoch(data_args.data_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=1, # batch size is 1 packed dataset
        num_workers=data_args.num_workers,
        pin_memory=True,
        collate_fn=collate_wrapper(),
        drop_last=True,
        prefetch_factor=data_args.prefetch_factor,
        timeout=300,  # 5-min timeout to prevent worker hangs from deadlocking NCCL
    )

    # Setup validation DataLoader
    if data_args.val_split_ratio > 0 and training_args.eval_every > 0:
        val_num_workers = max(1, data_args.num_workers // 2)
        # Rebuild dataset_config because build_datasets() mutates grouped_datasets via pop()
        with open(data_args.dataset_config_file, "r") as stream:
            val_dataset_meta = yaml.safe_load(stream)
        val_dataset_config = DataConfig(grouped_datasets=val_dataset_meta)
        if training_args.visual_und:
            val_dataset_config.vit_patch_size = model_args.vit_patch_size
            val_dataset_config.max_num_patch_per_side = model_args.vit_max_num_patch_per_side
        if training_args.visual_gen:
            val_dataset_config.vae_image_downsample = vae_image_downsample
            val_dataset_config.max_latent_size = model_args.max_latent_size
            val_dataset_config.text_cond_dropout_prob = model_args.text_cond_dropout_prob
            val_dataset_config.vae_cond_dropout_prob = model_args.vae_cond_dropout_prob
            val_dataset_config.vit_cond_dropout_prob = model_args.vit_cond_dropout_prob
        val_dataset_config.cot_loss_weight = dataset_config.cot_loss_weight
        val_dataset = PackedDataset(
            val_dataset_config,
            tokenizer=tokenizer,
            special_tokens=new_token_ids,
            local_rank=dist.get_rank(),
            world_size=dist.get_world_size(),
            num_workers=val_num_workers,
            expected_num_tokens=training_args.expected_num_tokens,
            max_num_tokens_per_sample=data_args.max_num_tokens_per_sample,
            max_num_tokens=data_args.max_num_tokens,
            max_buffer_size=data_args.max_buffer_size,
            prefer_buffer_before=data_args.prefer_buffer_before,
            interpolate_pos=model_args.interpolate_pos,
            use_flex=training_args.use_flex,
            data_status=None,  # never resume val
            split="val",
            val_split_ratio=data_args.val_split_ratio,
        )
        val_dataset.set_epoch(data_args.data_seed)  # same seed → same split
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            num_workers=val_num_workers,
            pin_memory=True,
            collate_fn=collate_wrapper(),
            drop_last=True,
            prefetch_factor=2,
        )
        val_iter = iter(val_loader)
    else:
        val_loader = None
        val_iter = None

    # Setup deterministic fixed-eval DataLoader for debug runs.
    _debug_eval_cfg_str = os.environ.get("DEBUG_EVAL_CONFIG", "")
    _debug_eval_cfg = _json.loads(_debug_eval_cfg_str) if _debug_eval_cfg_str else {}
    if _debug_eval_cfg.get("enabled", False) and training_args.visual_gen:
        with open(data_args.dataset_config_file, "r") as stream:
            fixed_eval_meta = yaml.safe_load(stream)
        if "objaverse_cond_gen" not in fixed_eval_meta:
            logger.warning("DEBUG_EVAL_CONFIG requested, but objaverse_cond_gen is missing from dataset config")
            fixed_eval_loader = None
            fixed_eval_iter = None
        else:
            fixed_group = deepcopy(fixed_eval_meta["objaverse_cond_gen"])
            fixed_group["debug_fixed_sample"] = True
            fixed_group["debug_fixed_object_index"] = _debug_eval_cfg.get("fixed_object_index", 0)
            if _debug_eval_cfg.get("fixed_cond_pose_indices") is not None:
                fixed_group["debug_fixed_cond_pose_indices"] = _debug_eval_cfg["fixed_cond_pose_indices"]
                fixed_group["num_cond_views"] = len(_debug_eval_cfg["fixed_cond_pose_indices"])
            if _debug_eval_cfg.get("fixed_gen_pose_indices") is not None:
                fixed_group["debug_fixed_gen_pose_indices"] = _debug_eval_cfg["fixed_gen_pose_indices"]
                fixed_group["num_gen_views"] = len(_debug_eval_cfg["fixed_gen_pose_indices"])
            fixed_group["debug_fixed_ref_index"] = _debug_eval_cfg.get("fixed_ref_index", 0)
            fixed_group["debug_fixed_keypoint_seed"] = _debug_eval_cfg.get("fixed_keypoint_seed", 0)
            fixed_group["chain_prob"] = 0.0
            fixed_group["weight"] = 1.0
            fixed_group["is_mandatory"] = True

            fixed_eval_dataset_config = DataConfig(grouped_datasets={"objaverse_cond_gen": fixed_group})
            if training_args.visual_und:
                fixed_eval_dataset_config.vit_patch_size = model_args.vit_patch_size
                fixed_eval_dataset_config.max_num_patch_per_side = model_args.vit_max_num_patch_per_side
            if training_args.visual_gen:
                fixed_eval_dataset_config.vae_image_downsample = vae_image_downsample
                fixed_eval_dataset_config.max_latent_size = model_args.max_latent_size
                # Fixed eval should keep conditions intact so that repeated
                # measurements are probing the same task instance.
                fixed_eval_dataset_config.text_cond_dropout_prob = 0.0
                fixed_eval_dataset_config.vae_cond_dropout_prob = 0.0
                fixed_eval_dataset_config.vit_cond_dropout_prob = 0.0
                fixed_eval_dataset_config.fixed_packed_timestep = _debug_eval_cfg.get(
                    "fixed_packed_timestep", 0.0
                )
            fixed_eval_dataset_config.cot_loss_weight = dataset_config.cot_loss_weight

            fixed_eval_dataset = PackedDataset(
                fixed_eval_dataset_config,
                tokenizer=tokenizer,
                special_tokens=new_token_ids,
                local_rank=dist.get_rank(),
                world_size=dist.get_world_size(),
                num_workers=0,
                expected_num_tokens=1,
                max_num_tokens_per_sample=data_args.max_num_tokens_per_sample,
                max_num_tokens=data_args.max_num_tokens,
                max_buffer_size=1,
                prefer_buffer_before=0,
                interpolate_pos=model_args.interpolate_pos,
                use_flex=training_args.use_flex,
                data_status=None,
                split="train",
                val_split_ratio=0.0,
            )
            fixed_eval_dataset.set_epoch(_debug_eval_cfg.get("data_seed", data_args.data_seed))
            fixed_eval_loader = DataLoader(
                fixed_eval_dataset,
                batch_size=1,
                num_workers=0,
                pin_memory=True,
                collate_fn=collate_wrapper(),
                drop_last=True,
            )
            fixed_eval_iter = iter(fixed_eval_loader)
            logger.info(f"Debug fixed-eval config: {_debug_eval_cfg}")
    else:
        fixed_eval_loader = None
        fixed_eval_iter = None

    # Prepare models for training:
    if training_args.visual_gen:
        vae_model.to(device).eval()
    fsdp_model.train()
    if ema_model is not None:
        ema_model.eval()

    # Diagnostic: per-rank status file (overwritten each stage, zero stdout noise).
    # After NCCL timeout, run: cat /tmp/rank_*_status.txt
    _rank = dist.get_rank()
    def _update_status(step, stage, extra=""):
        mem = torch.cuda.max_memory_allocated() // 1024 // 1024
        with open(f"/tmp/rank_{_rank}_status.txt", "w") as _f:
            _f.write(f"step={step} stage={stage} gpu_mem={mem}MB {extra}\n")

    # Parse loss config from environment variable
    _loss_cfg_str = os.environ.get("LOSS_CONFIG", "{}")
    if not _loss_cfg_str:
        raise RuntimeError(
            "LOSS_CONFIG environment variable is not set. "
            "Please launch via launch.py with a YAML config that includes a 'loss:' section."
        )
    _loss_cfg = _json.loads(_loss_cfg_str)
    logger.info(f"Loss config: {list(_loss_cfg.keys())}")

    # Bench catch-up: if the last crash happened mid-bench, re-run on the latest
    # ckpt that lacks .bench_done before we start burning new training steps.
    _bench_cfg = load_bench_config()
    if _bench_cfg is not None:
        if dist.get_rank() == 0:
            resumed = maybe_resume_missing_bench(
                checkpoint_dir=training_args.checkpoint_dir,
                results_root=os.path.join(training_args.results_dir, "bench"),
                bench_cfg=_bench_cfg,
                logger=logger,
            )
            if resumed and resumed.get("metrics"):
                wandb.log(resumed["metrics"], step=resumed["step"])
        dist.barrier()

    # train loop
    best_val_loss = float("inf")
    start_time = time()
    stop_at_step = training_args.stop_at_step if training_args.stop_at_step is not None else training_args.total_steps
    logger.info(f"Training for {training_args.total_steps} steps (will stop at {stop_at_step}), starting at {train_step}...")
    for curr_step, data in enumerate(train_loader, start=train_step):
        _update_status(curr_step, "data_loaded")
        data = data.cuda(device).to_dict()
        data_indexes = data.pop('batch_data_indexes', None)
        ce_loss_weights = data.pop('ce_loss_weights', None)
        smoothap_pairs = data.pop('smoothap_pairs', None)
        gen_smoothap_pairs = data.pop('gen_smoothap_pairs', None)
        data.pop('packed_pose_indexes', None)
        data.pop('packed_pose_tensors', None)
        _update_status(curr_step, "vae_encode")

        # Build per-step loss_config with annealed temperature
        _step_loss_cfg = _json.loads(_loss_cfg_str)  # fresh copy each step for temperature
        for _sname in ("smoothap", "gen_smoothap"):
            _scfg = _step_loss_cfg.get(_sname, {})
            if _scfg.get("enabled", False) and _scfg.get("temp_schedule"):
                _scfg["temperature"] = _smoothap_temperature(
                    _scfg["temp_schedule"], _scfg.get("temp_start", 0.01),
                    _scfg.get("temp_end", 0.01), _scfg.get("temp_steps"),
                    curr_step,
                )

        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            if training_args.visual_gen:
                with torch.no_grad():
                    data['padded_latent'] = vae_model.encode(data.pop('padded_images'))
            _update_status(curr_step, "forward")
            loss_dict = fsdp_model(
                **data,
                smoothap_pairs=smoothap_pairs,
                gen_smoothap_pairs=gen_smoothap_pairs,
                loss_config=_step_loss_cfg,
            )

        _update_status(curr_step, "loss_compute")
        world_size = dist.get_world_size()

        # --- Inline loss normalization + weighted sum ---
        loss = torch.tensor(0.0, device=device)
        loss_log = {}     # detached losses for logging

        # CE
        if loss_dict["ce"] is not None:
            total_ce_tokens = torch.tensor(len(data['ce_loss_indexes']), device=device)
            dist.all_reduce(total_ce_tokens, op=dist.ReduceOp.SUM)
            _ce_cfg = _step_loss_cfg.get("cross_entropy", {})
            ce_loss = loss_dict["ce"].sum() * world_size / total_ce_tokens
            loss = loss + _ce_cfg.get("weight", 1.0) * ce_loss
            loss_log["ce"] = ce_loss.detach()
        else:
            total_ce_tokens = torch.tensor(0, device=device)
            loss_log["ce"] = torch.tensor(0, device=device)

        # MSE
        if loss_dict["mse"] is not None:
            total_mse_tokens = torch.tensor(len(data['mse_loss_indexes']), device=device)
            dist.all_reduce(total_mse_tokens, op=dist.ReduceOp.SUM)
            _mse_cfg = _step_loss_cfg.get("mse", {})
            mse_loss = loss_dict["mse"].mean(dim=-1).sum() * world_size / total_mse_tokens
            loss = loss + _mse_cfg.get("weight", 1.0) * mse_loss
            loss_log["mse"] = mse_loss.detach()
        else:
            total_mse_tokens = torch.tensor(0, device=device)
            loss_log["mse"] = torch.tensor(0, device=device)

        # SmoothAP (VIT-side, already scalar from forward)
        if loss_dict.get("smoothap") is not None:
            _sap_cfg = _step_loss_cfg.get("smoothap", {})
            loss = loss + _sap_cfg.get("weight", 1.0) * loss_dict["smoothap"]
            loss_log["smoothap"] = loss_dict["smoothap"].detach()
        else:
            loss_log["smoothap"] = torch.tensor(0, device=device)

        # GenSmoothAP (generation-side, already scalar from forward)
        if loss_dict.get("gen_smoothap") is not None:
            _gs_cfg = _step_loss_cfg.get("gen_smoothap", {})
            loss = loss + _gs_cfg.get("weight", 1.0) * loss_dict["gen_smoothap"]
            loss_log["gen_smoothap"] = loss_dict["gen_smoothap"].detach()
        else:
            loss_log["gen_smoothap"] = torch.tensor(0, device=device)

        # Sim stats from forward (for logging)
        _smoothap_sim_stats = loss_dict.get("_smoothap_sim_stats")
        _gen_smoothap_sim_stats = loss_dict.get("_gen_smoothap_sim_stats")

        # Replace NaN loss with zero to keep all FSDP ranks in sync.
        # Using `continue` would skip backward/optimizer which contain
        # collective ops (allgather/reduce_scatter), causing NCCL deadlock.
        if torch.isnan(loss):
            logger.warning(f"Step {curr_step}: Loss is NaN, replacing with zero loss to keep ranks in sync")
            loss = torch.tensor(0.0, device=device, requires_grad=True)
        
        optimizer.zero_grad()
        _update_status(curr_step, "backward", extra=f"loss={loss.item():.4f}")
        loss.backward()
        _update_status(curr_step, "optimizer")
        total_norm = fsdp_model.clip_grad_norm_(training_args.max_grad_norm)
        # Capture per-module grad norms before optimizer.step() frees FSDP grad buffers
        _gn_gen_refine = param_grad_norm(fsdp_model, "gen_refine_conv")
        _gn_llm2vae = param_grad_norm(fsdp_model, "llm2vae")
        _gn_lm_head = param_grad_norm(fsdp_model, "lm_head")
        optimizer.step()
        scheduler.step()
        if ema_model is not None:
            fsdp_ema_update(ema_model, fsdp_model, decay=training_args.ema)

        # Log loss values:
        if curr_step % training_args.log_every == 0:
            total_samples = torch.tensor(len(data['sample_lens']), device=device)
            dist.all_reduce(total_samples, op=dist.ReduceOp.SUM)

            # Measure training speed:
            torch.cuda.synchronize()
            end_time = time()
            steps_per_sec = training_args.log_every / (end_time - start_time)
            message = f"(step={curr_step:07d}) "
            wandb_log = {}
            for key, value in loss_log.items():
                # Reduce loss history over all processes:
                avg_loss = torch.tensor(value.item(), device=device)
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / dist.get_world_size()
                message += f"Train Loss {key}: {avg_loss:.4f}, "
                wandb_log[key] = avg_loss
            message += f"Train Steps/Sec: {steps_per_sec:.2f}, "

            wandb_log['lr'] = optimizer.param_groups[0]['lr']
            wandb_log['total_mse_tokens'] = total_mse_tokens.item()
            wandb_log['total_ce_tokens'] = total_ce_tokens.item()
            wandb_log['total_norm'] = total_norm.item()
            wandb_log['total_samples'] = total_samples.item()

            # Per-task gradient norm monitoring (captured before optimizer.step)
            wandb_log['grad_norm/gen_refine_conv'] = _gn_gen_refine
            wandb_log['grad_norm/llm2vae'] = _gn_llm2vae
            wandb_log['grad_norm/lm_head'] = _gn_lm_head
            message += f"grad_norm/gen_refine_conv: {_gn_gen_refine:.4f}, "
            message += f"grad_norm/llm2vae: {_gn_llm2vae:.4f}, "

            # Similarity stats + loss breakdown logging
            for _ss_name, _ss in [("smoothap", _smoothap_sim_stats),
                                  ("gen_smoothap", _gen_smoothap_sim_stats)]:
                if _ss is not None:
                    for k, v in _ss.items():
                        wandb_log[f'{_ss_name}/{k}'] = v
                        message += f"{_ss_name}/{k}: {v:.4f}, "
                    _gap = _ss['pos_sim'] - _ss['neg_sim']
                    wandb_log[f'{_ss_name}/gap'] = _gap
                    message += f"{_ss_name}/gap: {_gap:.4f}, "
                    if 'hardest_neg_sim' in _ss:
                        _hgap = _ss['pos_sim'] - _ss['hardest_neg_sim']
                        wandb_log[f'{_ss_name}/hardest_gap'] = _hgap
                        message += f"{_ss_name}/hardest_gap: {_hgap:.4f}, "
            # Gen-SmoothAP loss breakdown (ap_loss vs pos_reg)
            _gs_ap_loss = loss_dict.get("_gen_smoothap_ap_loss")
            _gs_pos_reg = loss_dict.get("_gen_smoothap_pos_reg")
            if _gs_ap_loss is not None:
                wandb_log['gen_smoothap/ap_loss'] = _gs_ap_loss.item()
                message += f"gen_smoothap/ap_loss: {_gs_ap_loss.item():.4f}, "
            if _gs_pos_reg is not None:
                wandb_log['gen_smoothap/pos_reg'] = _gs_pos_reg.item()
                message += f"gen_smoothap/pos_reg: {_gs_pos_reg.item():.4f}, "
            _gs_infonce = loss_dict.get("_gen_smoothap_infonce_loss")
            if _gs_infonce is not None:
                wandb_log['gen_smoothap/infonce_loss'] = _gs_infonce.item()
                message += f"gen_smoothap/infonce_loss: {_gs_infonce.item():.4f}, "

            logger.info(message)

            mem_allocated = torch.tensor(torch.cuda.max_memory_allocated() / 1024**2, device=device)
            dist.all_reduce(mem_allocated, op=dist.ReduceOp.MAX)
            wandb_log['mem_allocated'] = mem_allocated
            mem_cache = torch.tensor(torch.cuda.max_memory_reserved() / 1024**2, device=device)
            dist.all_reduce(mem_cache, op=dist.ReduceOp.MAX)
            wandb_log['mem_cache'] = mem_cache

            if dist.get_rank() == 0:
                wandb.log(wandb_log, step=curr_step)
            start_time = time()

        if data_status is None:
            data_status = {}
        for item in data_indexes:
            if item['dataset_name'] not in data_status.keys():
                data_status[item['dataset_name']] = {}
            data_status[item['dataset_name']][item['worker_id']] = item['data_indexes']

        if fixed_eval_iter is not None and curr_step % _debug_eval_cfg.get("every", 10) == 0:
            fixed_log, fixed_eval_iter = evaluate_fixed_sample(
                fsdp_model, fixed_eval_iter, fixed_eval_loader,
                vae_model if training_args.visual_gen else None,
                training_args, _step_loss_cfg, device, _debug_eval_cfg,
            )
            if dist.get_rank() == 0:
                logger.info(f"(step={curr_step:07d}) FixedEval: {fixed_log}")
                wandb.log(fixed_log, step=curr_step)

        # Validation
        if val_iter is not None and curr_step > 0 and curr_step % training_args.eval_every == 0:
            val_log, val_total_loss, val_iter = evaluate(
                fsdp_model, val_iter, val_loader, training_args.eval_steps,
                vae_model if training_args.visual_gen else None,
                training_args, _step_loss_cfg, device,
            )
            if dist.get_rank() == 0:
                logger.info(f"(step={curr_step:07d}) Val: {val_log}")
                wandb.log(val_log, step=curr_step)

            torch.cuda.empty_cache()  # Free validation memory before potential checkpoint save

            # Save best checkpoint
            if training_args.save_best_eval and val_total_loss < best_val_loss:
                best_val_loss = val_total_loss
                best_ckpt_dir = os.path.join(training_args.checkpoint_dir, "best")
                # Delete previous best checkpoint before saving new one
                if dist.get_rank() == 0:
                    logger.info(f"New best val loss: {val_total_loss:.4f}, saving best checkpoint...")
                    if os.path.exists(best_ckpt_dir):
                        try:
                            shutil.rmtree(best_ckpt_dir)
                            logger.info(f"Deleted previous best checkpoint: {best_ckpt_dir}")
                        except Exception as e:
                            logger.warning(f"Failed to delete previous best checkpoint: {e}")
                dist.barrier()
                if dist.get_rank() == 0:
                    gather_list_best = [None] * dist.get_world_size()
                else:
                    gather_list_best = None
                dist.gather_object(data_status, gather_list_best, dst=0)
                FSDPCheckpoint.fsdp_save_ckpt(
                    ckpt_dir=os.path.join(training_args.checkpoint_dir, "best"),
                    train_steps=curr_step,
                    model=fsdp_model,
                    ema_model=None,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    logger=logger,
                    fsdp_config=fsdp_config,
                    data_status=gather_list_best,
                )
                dist.barrier()

                # Bench hook on best ckpt
                if _bench_cfg is not None and _bench_cfg.get("after_best"):
                    best_ckpt_path = os.path.join(
                        training_args.checkpoint_dir, "best", f"{curr_step:07d}"
                    )
                    if dist.get_rank() == 0:
                        populate_ckpt_for_bench(
                            best_ckpt_path, _bench_cfg["base_model_path"], logger=logger,
                        )
                        torch.cuda.empty_cache()
                        bench_metrics = run_external_benchmarks(
                            ckpt_dir=best_ckpt_path,
                            step=curr_step,
                            bench_cfg=_bench_cfg,
                            results_root=os.path.join(training_args.results_dir, "bench_best"),
                            logger=logger,
                        )
                        if bench_metrics:
                            wandb.log(bench_metrics, step=curr_step)
                            write_bench_marker(best_ckpt_path, curr_step, bench_metrics)
                    dist.barrier()

        if curr_step > 0 and curr_step % training_args.save_every == 0:
            if dist.get_rank() == 0:
                gather_list = [None] * dist.get_world_size()
            else:
                gather_list = None
            dist.gather_object(data_status, gather_list, dst=0)

            FSDPCheckpoint.fsdp_save_ckpt(
                ckpt_dir=training_args.checkpoint_dir, 
                train_steps=curr_step, 
                model=fsdp_model, 
                ema_model=None,  # Skip saving EMA model to save storage space
                optimizer=optimizer, 
                scheduler=scheduler, 
                logger=logger,
                fsdp_config=fsdp_config,
                data_status=gather_list
            )

            # Delete old checkpoints (keep at most max_checkpoints)
            if dist.get_rank() == 0:
                try:
                    # Get all checkpoint directories
                    checkpoint_dirs = [d for d in os.listdir(training_args.checkpoint_dir) 
                                     if os.path.isdir(os.path.join(training_args.checkpoint_dir, d)) 
                                     and d.isdigit()]
                    checkpoint_dirs.sort(key=int)  # Sort by step number (oldest first)
                    logger.info(f"Found {len(checkpoint_dirs)} checkpoint directories: {checkpoint_dirs}")
                    
                    # Keep at most max_checkpoints, delete the oldest ones
                    while len(checkpoint_dirs) > training_args.max_checkpoints:
                        oldest_checkpoint = checkpoint_dirs.pop(0)  # Remove oldest from list
                        old_path = os.path.join(training_args.checkpoint_dir, oldest_checkpoint)
                        shutil.rmtree(old_path)
                        logger.info(f"Deleted old checkpoint folder: {old_path}")
                    
                    logger.info(f"Now keeping {len(checkpoint_dirs)} checkpoints (max: {training_args.max_checkpoints})")
                except Exception as e:
                    logger.warning(f"Failed to delete old checkpoints: {e}")

            dist.barrier()

            # Bench hook on normal save
            if _bench_cfg is not None and _bench_cfg.get("after_save"):
                ckpt_path = os.path.join(
                    training_args.checkpoint_dir, f"{curr_step:07d}"
                )
                if dist.get_rank() == 0:
                    populate_ckpt_for_bench(
                        ckpt_path, _bench_cfg["base_model_path"], logger=logger,
                    )
                    torch.cuda.empty_cache()
                    bench_metrics = run_external_benchmarks(
                        ckpt_dir=ckpt_path,
                        step=curr_step,
                        bench_cfg=_bench_cfg,
                        results_root=os.path.join(training_args.results_dir, "bench"),
                        logger=logger,
                    )
                    if bench_metrics:
                        wandb.log(bench_metrics, step=curr_step)
                        write_bench_marker(ckpt_path, curr_step, bench_metrics)
                dist.barrier()

        # Check if we should stop training
        if curr_step >= stop_at_step:
            logger.info(f"Reached stop_at_step={stop_at_step}, stopping training...")
            break

    logger.info("Done!")
    if dist.get_rank() == 0:
        wandb.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
