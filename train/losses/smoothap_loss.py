"""SmoothAP loss for multiview equivariance training.

Ported from ``reference/3DCorrEnhance/finetune.py:193-219``.
Registered into the modular loss system via :func:`register_loss`.

Memory-safe implementation:
1. Query keypoints are processed in chunks of ``chunk_size``.
2. Within each chunk, the total number of positive pairs is capped at
   ``max_pos_per_chunk`` by random sub-sampling.  This gives a hard upper
   bound on the ``(num_pos, K)`` intermediate tensors produced by the
   sigmoid ranking, which is the actual OOM bottleneck.
"""

import math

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

    Config keys (passed via YAML ``loss:`` section):
        temperature (float): Sigmoid temperature.  Default ``0.01``.
        pos_thresh (float): 3D distance below which two points are positive.
            Default ``5e-3``.
        neg_thresh (float): 3D distance above which a point counts as negative.
            Default ``0.1``.
        chunk_size (int): Number of query keypoints per chunk.  Default ``256``.
        max_pos_per_chunk (int): Maximum positive pairs to process per chunk.
            Excess pairs are randomly sub-sampled.  Default ``128``.
        max_neg_per_pos (int): Maximum negative columns used per positive for
            the ranking sum.  Default ``0`` (use all).  Setting this to e.g.
            ``500`` prevents Direction-2 AP from being drowned by thousands of
            negatives, which otherwise causes the loss to plateau.
    """

    def __init__(self, temperature: float = 0.01, pos_thresh: float = 5e-3,
                 neg_thresh: float = 0.1, chunk_size: int = 256,
                 max_pos_per_chunk: int = 128, max_neg_per_pos: int = 0,
                 hard_neg_mining: bool = False,
                 temp_schedule=None, temp_start=None, temp_end=None,
                 temp_steps=None,
                 **kwargs):
        self.temperature = temperature
        self.temp_schedule = temp_schedule        # None | "linear" | "cosine"
        self.temp_start = temp_start or temperature
        self.temp_end = temp_end or temperature
        self.temp_steps = temp_steps              # None = use total_steps
        self.pos_thresh = pos_thresh
        self.neg_thresh = neg_thresh
        self.chunk_size = chunk_size
        self.max_pos_per_chunk = max_pos_per_chunk
        self.max_neg_per_pos = max_neg_per_pos  # 0 = use all negatives
        self.hard_neg_mining = hard_neg_mining

    def _get_temperature(self, context):
        """Return current temperature, optionally annealed by schedule."""
        if self.temp_schedule is None:
            return self.temperature
        total = self.temp_steps or context.get("total_steps", 1)
        t = min(context.get("curr_step", 0) / max(total, 1), 1.0)
        if self.temp_schedule == "cosine":
            return self.temp_end + 0.5 * (self.temp_start - self.temp_end) * (1 + math.cos(math.pi * t))
        elif self.temp_schedule == "linear":
            return self.temp_start + (self.temp_end - self.temp_start) * t
        raise ValueError(f"Unknown temp_schedule: {self.temp_schedule}")

    def compute(self, loss_raw: dict, context: dict):
        smoothap_data = loss_raw.get("smoothap")
        if smoothap_data is None:
            return None

        # Force FP32 to avoid bf16 gradient underflow — data is small
        # (B × K × C where K~3000, C~256) so the overhead is negligible.
        desc_1 = smoothap_data['desc_1'].float()    # (B, K, C)
        desc_2 = smoothap_data['desc_2'].float()    # (B, K, C)
        pts3d_1 = smoothap_data['pts3d_1'].float()  # (B, K, 3)
        pts3d_2 = smoothap_data['pts3d_2'].float()  # (B, K, 3)

        B, K, C = desc_1.shape
        chunk = self.chunk_size
        max_pos = self.max_pos_per_chunk
        temp = self._get_temperature(context)

        all_ap = []
        all_pos_sim_sum = 0.0
        all_pos_count = 0
        all_neg_sim_sum = 0.0
        all_neg_count = 0

        for start in range(0, K, chunk):
            end = min(start + chunk, K)

            # Slice the query (view-1) chunk
            d1 = desc_1[:, start:end]        # (B, C_len, C)
            p1 = pts3d_1[:, start:end]       # (B, C_len, 3)

            # Compute only the chunk rows of the full K×K matrices
            dist_chunk = torch.cdist(p1, pts3d_2)                  # (B, C_len, K)
            sim_chunk = torch.bmm(d1, desc_2.transpose(-1, -2))   # (B, C_len, K)

            # Find positive pairs within this chunk
            pos_idxs = torch.nonzero(dist_chunk < self.pos_thresh, as_tuple=False)
            if pos_idxs.shape[0] == 0:
                del dist_chunk, sim_chunk
                continue

            # Cap the number of positives to bound memory
            if pos_idxs.shape[0] > max_pos:
                perm = torch.randperm(pos_idxs.shape[0], device=pos_idxs.device)[:max_pos]
                pos_idxs = pos_idxs[perm]

            pos_sim = sim_chunk[pos_idxs[:, 0], pos_idxs[:, 1], pos_idxs[:, 2]]
            sim_rows = sim_chunk[pos_idxs[:, 0], pos_idxs[:, 1]]       # (P, K)
            dist_rows = dist_chunk[pos_idxs[:, 0], pos_idxs[:, 1]]     # (P, K)
            neg_mask = dist_rows > self.neg_thresh                      # (P, K)

            # Free chunk matrices — only sim_rows/dist_rows/neg_mask remain
            del dist_chunk, sim_chunk

            # Sub-sample negatives per positive to keep ranking tractable.
            # With K=3000 negatives, Direction 2's sigmoid sum drowns the
            # positive signal, causing loss to plateau at ~0.55.
            if self.max_neg_per_pos > 0:
                n_neg_cols = neg_mask.shape[1]
                if n_neg_cols > self.max_neg_per_pos:
                    if self.hard_neg_mining:
                        # Per-positive top-K hardest negatives (highest similarity)
                        sim_neg = sim_rows.masked_fill(~neg_mask, float('-inf'))
                        _, topk_idx = sim_neg.topk(self.max_neg_per_pos, dim=-1)
                        sim_rows = sim_rows.gather(-1, topk_idx)
                        neg_mask = neg_mask.gather(-1, topk_idx)
                    else:
                        # Random subset of columns (shared across all
                        # positives in this chunk for efficiency).
                        col_perm = torch.randperm(n_neg_cols, device=neg_mask.device)[:self.max_neg_per_pos]
                        sim_rows = sim_rows[:, col_perm]
                        neg_mask = neg_mask[:, col_perm]

            # Direction 1  (reference finetune.py L206-L209)
            rpos = _sigmoid(pos_sim - 1., temp=temp) + 1
            rall = rpos + torch.sum(
                _sigmoid(sim_rows - 1., temp=temp) * neg_mask.float(),
                -1,
            )
            ap1 = rpos / rall

            # Direction 2  (reference finetune.py L212-L215)
            rpos2 = _sigmoid(1. - pos_sim, temp=temp) + 1
            rall2 = rpos2 + torch.sum(
                _sigmoid(sim_rows - pos_sim[:, None], temp=temp) * neg_mask.float(),
                -1,
            )
            ap2 = rpos2 / rall2

            ap = (ap1 + ap2) / 2
            all_ap.append(ap)

            # Collect similarity stats for monitoring
            all_pos_sim_sum += pos_sim.detach().sum().item()
            all_pos_count += pos_sim.shape[0]
            all_neg_sim_sum += (sim_rows.detach() * neg_mask.float()).sum().item()
            all_neg_count += neg_mask.sum().item()

            del pos_sim, sim_rows, dist_rows, neg_mask

        if all_pos_count > 0:
            self._sim_stats = {
                'pos_sim': all_pos_sim_sum / all_pos_count,
                'neg_sim': all_neg_sim_sum / max(all_neg_count, 1),
            }

        if len(all_ap) == 0:
            return torch.tensor(0.0, device=desc_1.device, requires_grad=True)

        all_ap = torch.cat(all_ap, dim=0)
        return torch.mean(1. - all_ap)
