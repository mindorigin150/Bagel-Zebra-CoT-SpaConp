"""MSE loss for VAE latents — extracted from pretrain_unified_navit.py lines 633-643."""

import torch
import torch.distributed as dist

from train.losses import register_loss


@register_loss("mse")
class MSELoss:
    """VAE latent MSE loss.

    Exactly replicates the original hard-coded logic.
    """

    def compute(self, loss_raw: dict, context: dict):
        mse = loss_raw.get("mse")
        if mse is None:
            return None

        total_mse_tokens = context["total_mse_tokens"]
        world_size = context["world_size"]

        return mse.mean(dim=-1).sum() * world_size / total_mse_tokens
