"""General K-task MGDA solver (Sener & Koltun, NeurIPS 2018).

Finds the minimum-norm point in the convex hull of per-task gradients:

    min_{α ∈ Δ_K}  αᵀ G α

where G is the Gram matrix of task gradients and Δ_K is the K-simplex.
Uses the Frank-Wolfe algorithm which only needs K*(K+1)/2 dot-products.
"""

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
    mgda_grads: dict = None,
) -> tuple:
    """Apply MGDA at *branching_state* for the specified tasks.

    Args:
        grad_losses: ``{name: loss_scalar_with_grad}`` — third return value
            of :func:`compute_total_loss`.
        branching_state: Shared representation tensor (e.g. ``last_hidden_state``)
            that all task branches originate from.
        mgda_tasks: Task names to include in the MGDA optimisation.
        mgda_grads: Pre-computed per-task gradient vectors at *branching_state*
            (computed inside the model forward while FSDP params are still
            materialised).  When provided, ``torch.autograd.grad`` is skipped.

    Returns:
        ``(total_loss, alphas_dict)`` where *alphas_dict* maps task names
        to their MGDA weights (empty dict if fewer than 2 tasks are active).
    """
    if mgda_grads is None:
        mgda_grads = {}

    task_names = []
    task_losses = []
    per_task_grads = []
    for name in mgda_tasks:
        val = grad_losses.get(name)
        if val is not None and val.requires_grad and name in mgda_grads:
            task_names.append(name)
            task_losses.append(val)
            per_task_grads.append(mgda_grads[name])

    # Fewer than 2 active MGDA tasks → fall back to plain sum
    if len(task_losses) < 2:
        total = sum(v for v in grad_losses.values() if v.requires_grad)
        return total, {}

    alphas = mgda_solve(per_task_grads)

    # Reweight MGDA tasks
    loss = sum(a * l for a, l in zip(alphas, task_losses))
    # Add back any losses NOT in MGDA (keep their original value)
    for name, val in grad_losses.items():
        if name not in task_names:
            loss = loss + val

    return loss, dict(zip(task_names, alphas))
