"""
Modular loss system with a simple registry.

New losses can be added by:
  1. Creating a new file in ``train/losses/`` (e.g. ``kl_loss.py``).
  2. Decorating the class with ``@register_loss("my_loss_name")``.
  3. Adding ``from train.losses.my_loss import *`` at the bottom of this file.

The training loop calls :func:`build_losses` once and :func:`compute_total_loss`
every step.
"""

import torch

LOSS_REGISTRY: dict[str, type] = {}


def register_loss(name: str):
    """Class decorator that registers a loss under *name*."""
    def decorator(cls):
        LOSS_REGISTRY[name] = cls
        return cls
    return decorator


def build_losses(loss_config: dict) -> list:
    """Build a list of ``(name, weight, instance)`` tuples from a config dict.

    *loss_config* format::

        {
            "cross_entropy": {"weight": 1.0, "reweighting": False, ...},
            "mse":           {"weight": 1.0, ...},
        }

    Keys ``"enabled"`` (default ``False``) and ``"weight"`` (default ``1.0``)
    are consumed here; everything else is forwarded to the loss constructor.
    """
    losses = []
    for name, params in loss_config.items():
        if name == "mgda":             # MGDA config — not a loss, consumed by training loop
            continue
        if not params.get("enabled", False):
            continue
        if name not in LOSS_REGISTRY:
            raise ValueError(
                f"Unknown loss {name!r}. Available: {list(LOSS_REGISTRY.keys())}"
            )
        weight = params.get("weight", 1.0)
        loss_params = {k: v for k, v in params.items() if k not in ("enabled", "weight")}
        losses.append((name, weight, LOSS_REGISTRY[name](**loss_params)))
    return losses


def compute_total_loss(
    losses: list,
    loss_raw: dict,
    context: dict,
) -> tuple[torch.Tensor, dict]:
    """Compute the weighted sum of all active losses.

    Args:
        losses: Output of :func:`build_losses`.
        loss_raw: Model forward output — ``{"ce": tensor|None, "mse": tensor|None}``.
        context: Dict with at least ``device``, ``world_size``, and per-loss
                 extras (``total_ce_tokens``, ``ce_loss_weights``, …).

    Returns:
        ``(total_loss, log_dict)`` where *log_dict* maps loss names to their
        detached scalar values (for logging).
    """
    total = torch.tensor(0.0, device=context["device"])
    log_dict: dict[str, torch.Tensor] = {}
    grad_losses: dict[str, torch.Tensor] = {}
    for name, weight, loss_fn in losses:
        val = loss_fn.compute(loss_raw, context)
        if val is not None:
            log_dict[name] = val.detach()
            grad_losses[name] = val          # retain grad for MGDA
            total = total + weight * val
    return total, log_dict, grad_losses


# ---------- Auto-import all loss modules ----------
from train.losses.ce_loss import *   # noqa: F401, F403, E402
from train.losses.mse_loss import *  # noqa: F401, F403, E402
from train.losses.smoothap_loss import *  # noqa: F401, F403, E402
from train.losses.gen_smoothap_loss import *  # noqa: F401, F403, E402
