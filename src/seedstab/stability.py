"""Latent-level seed stability, following Gerasimov et al. (arXiv 2606.12138), Sec. 3.2 and 4.

For an anchor run and N other runs, latent i "reappears" in run k if
max_j cos(anchor_i, run_k_j) >= theta. The stability score is p_hat_i = (number of runs in
which it reappears) / N. With eps = 0.05 a latent is stable if p_hat >= 1 - eps and unstable
if p_hat <= eps.

With N = 4 other runs p_hat takes values in {0, .25, .5, .75, 1}, so "stable" means it
reappears in all four and "unstable" in none. That is coarser than the paper's N = 95.

For bilinear latents the sign of a form is a gauge freedom of the tied autoencoder
(W_i -> -W_i flips z_i and leaves the reconstruction unchanged), so callers pass |cos|.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor


def best_match(cos: Tensor) -> Tensor:
    """Per anchor latent (row), its largest cosine with any latent of the other run."""
    return cos.max(dim=1).values


def mutual_best_match(cos: Tensor) -> Tensor:
    """One-to-one variant of `best_match`: the cosine of anchor latent i with its best
    partner j, kept only if i is also the best partner of j; otherwise -1 (never a match).
    Several anchor latents can no longer claim the same latent of the other run."""
    val, j = cos.max(dim=1)
    i_back = cos.argmax(dim=0)
    mutual = i_back[j] == torch.arange(cos.shape[0], device=cos.device)
    return torch.where(mutual, val, torch.full_like(val, -1.0))


def p_hat(best: Tensor, theta: float) -> Tensor:
    """`best` is (N, k): row n holds best_match(anchor vs run n). Returns (k,)."""
    return (best >= theta).double().mean(0)


def fractions(p: Tensor, eps: float = 0.05) -> dict[str, float]:
    return {"stable": (p >= 1 - eps).double().mean().item(),
            "unstable": (p <= eps).double().mean().item(),
            "mean_p": p.mean().item()}


def sweep(best: Tensor, thetas, eps: float = 0.05) -> list[dict[str, float]]:
    return [{"theta": float(t), **fractions(p_hat(best, float(t)), eps)} for t in thetas]


def hungarian(cos: Tensor) -> Tensor:
    """One-to-one assignment maximising the total cosine. Returns (k_a,) cosines of each
    anchor latent with its assigned partner (0 if it has none, when k_a > k_b)."""
    c = cos.detach().cpu().double().numpy()
    rows, cols = linear_sum_assignment(c, maximize=True)
    out = np.zeros(c.shape[0])
    out[rows] = c[rows, cols]
    return torch.from_numpy(out)


def match_iou(best: Tensor, assigned: Tensor, theta: float) -> float:
    """IoU between the anchor latents matched by max-matching and by one-to-one matching."""
    a, b = best >= theta, assigned.to(best.device) >= theta
    union = (a | b).sum().item()
    return (a & b).sum().item() / union if union else float("nan")


def null_threshold(null_best: Tensor, q: float = 0.999) -> float:
    """Cosine exceeded by a fraction 1 - q of best matches between unrelated runs."""
    return torch.quantile(null_best.flatten().double().cpu(), q).item()
