"""General K-task MGDA solver (Sener & Koltun, NeurIPS 2018).

Finds the minimum-norm point in the convex hull of per-task gradients:

    min_{α ∈ Δ_K}  αᵀ G α

where G is the Gram matrix of task gradients and Δ_K is the K-simplex.
Uses the Frank-Wolfe algorithm which only needs K*(K+1)/2 dot-products.
"""

from contextlib import nullcontext

import torch


def mgda_solve(grads: list, max_iter: int = 20, eps: float = 1e-6) -> list:
    """Solve the MGDA problem for K tasks.

    Args:
        grads: K flattened gradient vectors (should be .float() for numerical
               stability).
        max_iter: Maximum Frank-Wolfe iterations (K=2 converges in 1 step).
        eps: Convergence threshold.

    Returns:
        List of K floats (α_k ≥ 0, Σα_k = 1) — the Pareto-optimal weights.
    """
    K = len(grads)
    if K == 0:
        return []
    if K == 1:
        return [1.0]

    # Build Gram matrix (K×K) — only K*(K+1)/2 dot products
    G = torch.zeros(K, K, device=grads[0].device, dtype=torch.float32)
    for i in range(K):
        for j in range(i, K):
            dot = (grads[i] * grads[j]).sum()
            G[i, j] = dot
            G[j, i] = dot

    # Frank-Wolfe on the simplex
    alpha = torch.ones(K, device=G.device, dtype=torch.float32) / K

    for _ in range(max_iter):
        p = G @ alpha                               # (K,)
        t_star = p.argmin().item()

        # Closed-form line search:
        #   γ* = (pᵀα - p[t*]) / (pᵀα - 2·p[t*] + G[t*,t*])
        numer = (p * alpha).sum() - p[t_star]
        denom = (p * alpha).sum() - 2 * p[t_star] + G[t_star, t_star]

        if denom.abs() < eps:
            break
        gamma = (numer / denom).clamp(0.0, 1.0).item()
        if gamma < eps:
            break

        alpha = (1 - gamma) * alpha
        alpha[t_star] += gamma

    return alpha.tolist()


def apply_mgda(
    grad_losses: dict,
    branching_state: torch.Tensor,
    mgda_tasks: list,
    fsdp_model=None,
) -> tuple:
    """Apply MGDA at *branching_state* for the specified tasks.

    Args:
        grad_losses: ``{name: loss_scalar_with_grad}`` — third return value
            of :func:`compute_total_loss`.
        branching_state: Shared representation tensor (e.g. ``last_hidden_state``)
            that all task branches originate from.
        mgda_tasks: Task names to include in the MGDA optimisation.

    Returns:
        ``(total_loss, alphas_dict)`` where *alphas_dict* maps task names
        to their MGDA weights (empty dict if fewer than 2 tasks are active).
    """
    task_names = []
    task_losses = []
    for name in mgda_tasks:
        val = grad_losses.get(name)
        if val is not None and val.requires_grad:
            task_names.append(name)
            task_losses.append(val)

    # Fewer than 2 active MGDA tasks → fall back to plain sum
    if len(task_losses) < 2:
        total = sum(v for v in grad_losses.values() if v.requires_grad)
        return total, {}

    # Per-task gradients at the branching point (cheap — does NOT
    # back-propagate through the LLM backbone).
    # Disable cuDNN during backward: gen_refine_conv contains Conv2d layers
    # whose cuDNN backward kernels fail under autograd.grad + retain_graph.
    #
    # FSDP frees parameter data after forward.  The backward path here goes
    # through task heads (lm_head, llm2vae, gen_refine_conv) whose params
    # live in the root FSDP flat-param.  Re-materialise them temporarily
    # with summon_full_params (recurse=False keeps cost low — only root
    # params, not the backbone decoder layers).
    if fsdp_model is not None:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        unshard_ctx = FSDP.summon_full_params(fsdp_model, recurse=False, writeback=False)
    else:
        unshard_ctx = nullcontext()

    per_task_grads = []
    with unshard_ctx, \
         torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16), \
         torch.backends.cudnn.flags(enabled=False):
        for t_loss in task_losses:
            g = torch.autograd.grad(t_loss, branching_state, retain_graph=True)[0]
            per_task_grads.append(g.flatten().float())

    alphas = mgda_solve(per_task_grads)

    # Reweight MGDA tasks
    loss = sum(a * l for a, l in zip(alphas, task_losses))
    # Add back any losses NOT in MGDA (keep their original value)
    for name, val in grad_losses.items():
        if name not in task_names:
            loss = loss + val

    return loss, dict(zip(task_names, alphas))
