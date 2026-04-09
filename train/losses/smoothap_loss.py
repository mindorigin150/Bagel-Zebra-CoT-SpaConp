"""SmoothAP loss for multiview equivariance training.

Ported from ``reference/3DCorrEnhance/finetune.py:193-219``.

Memory-safe implementation:
1. Query keypoints are processed in chunks of ``chunk_size``.
2. Within each chunk, the total number of positive pairs is capped at
   ``max_pos_per_chunk`` by random sub-sampling.  This gives a hard upper
   bound on the ``(num_pos, K)`` intermediate tensors produced by the
   sigmoid ranking, which is the actual OOM bottleneck.
"""

import torch


def _sigmoid(tensor, temp=1.0):
    """Temperature-controlled sigmoid (reference: utils/functions.py:18-27)."""
    exponent = -tensor / temp
    exponent = torch.clamp(exponent, min=-50, max=50)
    return 1.0 / (1.0 + torch.exp(exponent))


def compute_temperature(temp_schedule, temp_start, temp_end, temp_steps, curr_step):
    """Compute annealed temperature for the current step.

    Args:
        temp_schedule: ``None``, ``"linear"``, or ``"cosine"``.
        temp_start: Starting temperature.
        temp_end: Ending temperature.
        temp_steps: Number of steps for the schedule (None = use total_steps).
        curr_step: Current training step.

    Returns:
        Current temperature value.
    """
    import math
    if temp_schedule is None:
        return temp_start
    total = max(temp_steps or 1, 1)
    t = min(curr_step / total, 1.0)
    if temp_schedule == "cosine":
        return temp_end + 0.5 * (temp_start - temp_end) * (1 + math.cos(math.pi * t))
    elif temp_schedule == "linear":
        return temp_start + (temp_end - temp_start) * t
    raise ValueError(f"Unknown temp_schedule: {temp_schedule}")


def compute_smoothap(
    desc_1, desc_2, pts3d_1, pts3d_2,
    temperature=0.01,
    pos_thresh=5e-3,
    neg_thresh=0.1,
    chunk_size=256,
    max_pos_per_chunk=128,
    max_neg_per_pos=0,
    hard_neg_mining=False,
    pos_reg_weight=0.0,
    pos_margin=0.0,
    infonce_temp=0.0,
):
    """Compute Smooth Average-Precision loss.

    Args:
        desc_1: ``(B, K, C)`` — L2-normalised descriptors from view 1.
        desc_2: ``(B, K, C)`` — L2-normalised descriptors from view 2.
        pts3d_1: ``(B, K, 3)`` — 3-D points from view 1.
        pts3d_2: ``(B, K, 3)`` — 3-D points from view 2.
        temperature: Sigmoid temperature.
        pos_thresh: 3-D distance below which two points are positive.
        neg_thresh: 3-D distance above which a point counts as negative.
        chunk_size: Number of query keypoints per chunk.
        max_pos_per_chunk: Maximum positive pairs per chunk.
        max_neg_per_pos: Maximum negatives per positive (0 = all).
        hard_neg_mining: Use top-K hardest negatives instead of random.

    Returns:
        ``(loss, sim_stats)`` where *loss* is a scalar tensor and *sim_stats*
        is a dict with ``pos_sim`` and ``neg_sim`` averages (or ``None`` if
        no positive pairs were found).
    """
    # Force FP32 to avoid bf16 gradient underflow — data is small
    # (B × K × C where K~3000, C~256) so the overhead is negligible.
    desc_1 = desc_1.float()
    desc_2 = desc_2.float()
    pts3d_1 = pts3d_1.float()
    pts3d_2 = pts3d_2.float()

    B, K, C = desc_1.shape
    chunk = chunk_size
    max_pos = max_pos_per_chunk

    all_ap = []
    all_pos_sim_raw = []  # un-detached pos_sim for regularization gradient
    all_pos_sim_sum = 0.0
    all_pos_count = 0
    all_neg_sim_sum = 0.0
    all_neg_count = 0
    all_infonce = []
    all_hardest_neg_sim_sum = 0.0
    all_hardest_neg_count = 0

    for start in range(0, K, chunk):
        end = min(start + chunk, K)

        # Slice the query (view-1) chunk
        d1 = desc_1[:, start:end]        # (B, C_len, C)
        p1 = pts3d_1[:, start:end]       # (B, C_len, 3)

        # Compute only the chunk rows of the full K×K matrices
        dist_chunk = torch.cdist(p1, pts3d_2)                  # (B, C_len, K)
        sim_chunk = torch.bmm(d1, desc_2.transpose(-1, -2))    # (B, C_len, K)

        # Find positive pairs within this chunk
        pos_idxs = torch.nonzero(dist_chunk < pos_thresh, as_tuple=False)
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
        neg_mask = dist_rows > neg_thresh                            # (P, K)

        # Free chunk matrices — only sim_rows/dist_rows/neg_mask remain
        del dist_chunk, sim_chunk

        # Collect similarity stats for monitoring
        if pos_reg_weight > 0 or pos_margin > 0:
            all_pos_sim_raw.append(pos_sim)
        all_pos_sim_sum += pos_sim.detach().sum().item()
        all_pos_count += pos_sim.shape[0]
        all_neg_sim_sum += (sim_rows.detach() * neg_mask.float()).sum().item()
        all_neg_count += neg_mask.sum().item()

        # --- hardest_neg_sim stats + InfoNCE (BEFORE neg sub-sampling) ---
        neg_sim_masked = sim_rows.masked_fill(~neg_mask, float('-inf'))
        hardest_neg, _ = neg_sim_masked.max(dim=-1)  # (P,)
        has_neg = hardest_neg > float('-inf')
        if has_neg.any():
            all_hardest_neg_sim_sum += hardest_neg[has_neg].detach().sum().item()
            all_hardest_neg_count += has_neg.sum().item()

        if infonce_temp > 0:
            pos_logit = pos_sim / infonce_temp                              # (P,)
            neg_logits = (sim_rows / infonce_temp).masked_fill(~neg_mask, float('-inf'))  # (P, K)
            all_logits = torch.cat([pos_logit.unsqueeze(-1), neg_logits], dim=-1)  # (P, K+1)
            infonce_per_pair = -pos_logit + torch.logsumexp(all_logits, dim=-1)    # (P,)
            all_infonce.append(infonce_per_pair)

        # Sub-sample negatives per positive to keep ranking tractable.
        if max_neg_per_pos > 0:
            n_neg_cols = neg_mask.shape[1]
            if n_neg_cols > max_neg_per_pos:
                if hard_neg_mining:
                    sim_neg = sim_rows.masked_fill(~neg_mask, float('-inf'))
                    _, topk_idx = sim_neg.topk(max_neg_per_pos, dim=-1)
                    sim_rows = sim_rows.gather(-1, topk_idx)
                    neg_mask = neg_mask.gather(-1, topk_idx)
                else:
                    col_perm = torch.randperm(n_neg_cols, device=neg_mask.device)[:max_neg_per_pos]
                    sim_rows = sim_rows[:, col_perm]
                    neg_mask = neg_mask[:, col_perm]

        # Direction 1  (reference finetune.py L206-L209)
        rpos = _sigmoid(pos_sim - 1., temp=temperature) + 1
        rall = rpos + torch.sum(
            _sigmoid(sim_rows - 1., temp=temperature) * neg_mask.float(),
            -1,
        )
        ap1 = rpos / rall

        # Direction 2  (reference finetune.py L212-L215)
        rpos2 = _sigmoid(1. - pos_sim, temp=temperature) + 1
        rall2 = rpos2 + torch.sum(
            _sigmoid(sim_rows - pos_sim[:, None], temp=temperature) * neg_mask.float(),
            -1,
        )
        ap2 = rpos2 / rall2

        ap = (ap1 + ap2) / 2
        all_ap.append(ap)

        del pos_sim, sim_rows, dist_rows, neg_mask

    sim_stats = None
    if all_pos_count > 0:
        sim_stats = {
            'pos_sim': all_pos_sim_sum / all_pos_count,
            'neg_sim': all_neg_sim_sum / max(all_neg_count, 1),
            'hardest_neg_sim': all_hardest_neg_sim_sum / max(all_hardest_neg_count, 1),
        }

    zero = torch.tensor(0.0, device=desc_1.device, requires_grad=True)

    if len(all_ap) == 0:
        return zero, zero, zero, sim_stats

    all_ap = torch.cat(all_ap, dim=0)
    ap_loss = torch.mean(1. - all_ap)

    # Positive similarity regularization
    if len(all_pos_sim_raw) > 0:
        cat_pos_sim = torch.cat(all_pos_sim_raw)
        if pos_margin > 0:
            pos_reg = torch.relu(pos_margin - cat_pos_sim).mean()
        else:
            pos_reg = (1.0 - cat_pos_sim).mean()
    else:
        pos_reg = zero

    # InfoNCE loss
    if len(all_infonce) > 0:
        infonce_loss = torch.cat(all_infonce).mean()
    else:
        infonce_loss = zero

    return ap_loss, pos_reg, infonce_loss, sim_stats
