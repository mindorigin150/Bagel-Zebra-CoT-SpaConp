"""Cross-entropy loss — extracted from pretrain_unified_navit.py lines 614-627."""

import torch
import torch.distributed as dist

from train.losses import register_loss


@register_loss("cross_entropy")
class CrossEntropyLoss:
    """Standard CE loss with optional ``ce_loss_reweighting``.

    Exactly replicates the original hard-coded logic.
    """

    def __init__(self, reweighting: bool = False, cot_loss_weight: float = 1.0, **kwargs):
        self.reweighting = reweighting
        self.cot_loss_weight = cot_loss_weight

    def compute(self, loss_raw: dict, context: dict):
        ce = loss_raw.get("ce")
        if ce is None:
            return None

        ce_loss_weights = context.get("ce_loss_weights")
        total_ce_tokens = context["total_ce_tokens"]
        world_size = context["world_size"]

        if self.reweighting and ce_loss_weights is not None:
            ce = ce * ce_loss_weights
            total_w = ce_loss_weights.sum()
            dist.all_reduce(total_w, op=dist.ReduceOp.SUM)
            return ce.sum() * world_size / total_w
        else:
            return ce.sum() * world_size / total_ce_tokens
