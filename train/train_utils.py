# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0

import logging
import os

import torch
import torch.distributed as dist
import torch.distributed.fsdp._traversal_utils as traversal_utils
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


def create_logger(logging_dir, rank, filename="log"):
    """
    Create a logger that writes to a log file and stdout.
    """
    if rank == 0 and logging_dir is not None:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[
                logging.StreamHandler(), 
                logging.FileHandler(f"{logging_dir}/{filename}.txt")
            ]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


def get_latest_ckpt(checkpoint_dir):
    step_dirs = [d for d in os.listdir(checkpoint_dir)
                 if os.path.isdir(os.path.join(checkpoint_dir, d)) and d.isdigit()]
    if len(step_dirs) == 0:
        return None
    step_dirs = sorted(step_dirs, key=lambda x: int(x))
    latest_step_dir = os.path.join(checkpoint_dir, step_dirs[-1])
    return latest_step_dir


def param_grad_norm(model, name_substr: str) -> float:
    """Compute total L2 grad norm for parameters whose FQN contains *name_substr*.

    For FSDP models, this replicates the gradient access pattern of
    ``FSDP.clip_grad_norm_()`` — iterating ``handle.flat_param._params``
    and all-reducing across ``model.process_group`` — so that sharded
    gradients are correctly aggregated across ranks.
    """
    if not isinstance(model, FSDP):
        total_sq = 0.0
        for name, param in model.named_parameters():
            if name_substr in name and param.grad is not None:
                total_sq += param.grad.detach().float().norm().item() ** 2
        return total_sq ** 0.5

    # FSDP path: access params through handles (same as clip_grad_norm_)
    total_sq = 0.0
    for handle in traversal_utils._get_fsdp_handles(model):
        if handle._use_orig_params and handle.flat_param._params is not None:
            for fqn, param in zip(handle.flat_param._fqns, handle.flat_param._params):
                if name_substr in fqn and param.grad is not None:
                    total_sq += param.grad.detach().float().norm().item() ** 2

    total_sq_t = torch.tensor(total_sq, device=model.compute_device)
    dist.all_reduce(total_sq_t, group=model.process_group)
    return total_sq_t.item() ** 0.5
