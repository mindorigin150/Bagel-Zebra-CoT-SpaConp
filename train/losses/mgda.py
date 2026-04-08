"""General K-task MGDA solver (Sener & Koltun, NeurIPS 2018).

Finds the minimum-norm point in the convex hull of per-task gradients:

    min_{α ∈ Δ_K}  αᵀ G α

where G is the Gram matrix of task gradients and Δ_K is the K-simplex.
Uses the Frank-Wolfe algorithm which only needs K*(K+1)/2 dot-products.
"""

import torch


def mgda_solve(grads: list, max_iter: int = 20, eps: float = 1e-30) -> tuple:
    """Solve the MGDA problem for K tasks.

    Args:
        grads: K flattened gradient vectors (should be .float() for numerical
               stability).
        max_iter: Maximum Frank-Wolfe iterations (K=2 converges in 1 step).
        eps: Convergence threshold.

    Returns:
        ``(alphas, gram_matrix)`` where *alphas* is a list of K floats
        (α_k ≥ 0, Σα_k = 1) and *gram_matrix* is the K×K Gram matrix.
    """
    K = len(grads)
    if K == 0:
        return [], None
    if K == 1:
        return [1.0], None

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

    return alpha.tolist(), G


def apply_mgda(
    grad_losses: dict,
    branching_state: torch.Tensor,
    mgda_tasks: list,
    mgda_grads: dict = None,
) -> dict:
    """Register backward hook on *branching_state* for MGDA reweighting.

    Does NOT modify the loss — task heads keep their original gradients.
    The hook replaces the gradient at *branching_state* with the MGDA-weighted
    combination so only the shared backbone receives the Pareto-optimal
    descent direction.

    Returns:
        ``alphas_dict`` mapping task names to MGDA weights (empty if < 2
        tasks are active).
    """
    if mgda_grads is None:
        mgda_grads = {}

    task_names = []
    per_task_grads = []
    for name in mgda_tasks:
        val = grad_losses.get(name)
        if val is not None and val.requires_grad and name in mgda_grads:
            task_names.append(name)
            per_task_grads.append(mgda_grads[name])

    if len(per_task_grads) < 2:
        return {}, {}

    alphas, G = mgda_solve(per_task_grads)

    # Build diagnostics: gradient norms and Gram matrix
    diag = {}
    for i, name in enumerate(task_names):
        diag[f"grad_norm_{name}"] = G[i, i].sqrt().item()
    for i in range(len(task_names)):
        for j in range(i + 1, len(task_names)):
            cos = G[i, j] / (G[i, i].sqrt() * G[j, j].sqrt() + 1e-12)
            diag[f"cos_{task_names[i]}_{task_names[j]}"] = cos.item()

    # MGDA-weighted gradient at the branching point
    mgda_grad = sum(a * g for a, g in zip(alphas, per_task_grads))
    mgda_grad = mgda_grad.reshape(branching_state.shape).to(branching_state.dtype)

    # Hook: replace branching_state gradient so backbone sees MGDA direction
    branching_state.register_hook(lambda grad: mgda_grad)

    return dict(zip(task_names, alphas)), diag
