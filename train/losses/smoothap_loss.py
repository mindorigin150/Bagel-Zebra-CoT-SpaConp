"""SmoothAP loss for multiview equivariance training.

Ported from ``reference/3DCorrEnhance/finetune.py:193-219``.
Registered into the modular loss system via :func:`register_loss`.
"""

import torch
from train.losses import register_loss


def _sigmoid(tensor, temp=1.0):
    """Temperature-controlled sigmoid (reference: utils/functions.py:18-27)."""
    exponent = -tensor / temp
    exponent = torch.clamp(exponent, min=-50, max=50)
    return 1.0 / (1.0 + torch.exp(exponent))


@register_loss("smoothap")
class SmoothAPLoss:
    """Smooth Average-Precision loss for 3D correspondence learning.

    Given paired keypoint descriptors from two views and their 3D coordinates,
    this loss encourages features of the *same* 3D point (across views) to be
    more similar than features of *different* 3D points.

    Config keys (passed via YAML ``loss:`` section):
        temperature (float): Sigmoid temperature.  Default ``0.01``.
        pos_thresh (float): 3D distance below which two points are positive.
            Default ``5e-3``.
        neg_thresh (float): 3D distance above which a point counts as negative.
            Default ``0.1``.
    """

    def __init__(self, temperature: float = 0.01, pos_thresh: float = 5e-3,
                 neg_thresh: float = 0.1, **kwargs):
        self.temperature = temperature
        self.pos_thresh = pos_thresh
        self.neg_thresh = neg_thresh

    def compute(self, loss_raw: dict, context: dict):
        smoothap_data = loss_raw.get("smoothap")
        if smoothap_data is None:
            return None

        desc_1 = smoothap_data['desc_1']  # (B, K, C)
        desc_2 = smoothap_data['desc_2']  # (B, K, C)
        pts3d_1 = smoothap_data['pts3d_1']  # (B, K, 3)
        pts3d_2 = smoothap_data['pts3d_2']  # (B, K, 3)

        # --- reference finetune.py:201-219 ---
        kp3d_dist = torch.cdist(pts3d_1, pts3d_2)  # B x S x T
        sim = torch.bmm(desc_1, desc_2.transpose(-1, -2))  # B x S x T

        pos_idxs = torch.nonzero(kp3d_dist < self.pos_thresh, as_tuple=False)
        if pos_idxs.shape[0] == 0:
            return torch.tensor(0.0, device=desc_1.device, requires_grad=True)

        pos_sim = sim[pos_idxs[:, 0], pos_idxs[:, 1], pos_idxs[:, 2]]

        # Direction 1  (reference L206-L209)
        rpos = _sigmoid(pos_sim - 1., temp=self.temperature) + 1
        neg_mask = kp3d_dist[pos_idxs[:, 0], pos_idxs[:, 1]] > self.neg_thresh
        rall = rpos + torch.sum(
            _sigmoid(sim[pos_idxs[:, 0], pos_idxs[:, 1]] - 1., temp=self.temperature) * neg_mask.float(),
            -1,
        )
        ap1 = rpos / rall

        # Direction 2  (reference L212-L215)
        rpos2 = _sigmoid(1. - pos_sim, temp=self.temperature) + 1
        rall2 = rpos2 + torch.sum(
            _sigmoid(
                sim[pos_idxs[:, 0], pos_idxs[:, 1]]
                - pos_sim[:, None].repeat(1, sim.shape[-1]),
                temp=self.temperature,
            ) * neg_mask.float(),
            -1,
        )
        ap2 = rpos2 / rall2

        ap = (ap1 + ap2) / 2
        return torch.mean(1. - ap)
