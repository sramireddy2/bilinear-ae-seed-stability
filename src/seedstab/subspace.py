"""Subspace-level reproducibility, computed from Gram matrices only.

Everything here takes Grams of *unit-normalised* latents, so it works the same for SAE
decoder directions (vectors in R^d) and bilinear forms (symmetric matrices, R^{d(d+1)/2}).

Notation: X_a is the (m_a x D) matrix whose rows are run a's selected latents, as vectors
in the ambient space. G_aa = X_a X_a^T, G_sa = X_s X_a^T.

Within-run and cross-run explained variance (Gerasimov et al., App. F.1):

    EV^(a)(r)    = ||P_a(r) X_a||^2 / ||X_a||^2
    EV^(a->s)(r) = ||P_a(r) X_s||^2 / ||X_s||^2

with P_a(r) the projector on the top-r singular directions of X_a (in the ambient space).
With G_aa = U diag(lam) U^T, those directions are V_r = X_a^T U_r lam_r^{-1/2}, so

    ||P_a(r) X_s||^2 = ||G_sa U_r lam_r^{-1/2}||_F^2.

Global similarity of the bilinear paper (Dooms et al., Eq. 5), with K the operator
sum_i W_i (x) W_i on the product space:

    Sim_F = 2 Tr(K K') / (||K||^2 + ||K'||^2) = 2 ||F_ab||_F^2 / (||F_aa||_F^2 + ||F_bb||_F^2)

where F_ab is the cross Gram of the (un-normalised) latents. The authors' code
(analysis/similarity.py, `pairwise`) computes the same expression with un-squared norms,
2 ||F_ab||_F / (||F_aa||_F + ||F_bb||_F). Both are returned.
"""
from __future__ import annotations

import torch
from torch import Tensor


def sim_f(f_ab: Tensor, f_aa: Tensor, f_bb: Tensor) -> dict[str, float]:
    ab, aa, bb = (x.double().norm().item() for x in (f_ab, f_aa, f_bb))
    return {"paper_eq5": 2 * ab ** 2 / (aa ** 2 + bb ** 2),
            "code_unsquared": 2 * ab / (aa + bb)}


def sim_h_code(f_ab: Tensor, f_aa: Tensor, f_bb: Tensor, topk: int = 1024) -> float:
    """Hungarian similarity as in the authors' `pairwise`: one-to-one matching restricted
    to each run's top-`topk` latents by squared norm, 2 sum F_ab[i, pi(i)] / (tr_a + tr_b)."""
    from scipy.optimize import linear_sum_assignment
    da, db = f_aa.diag(), f_bb.diag()
    ta, tb = da.argsort(descending=True)[:topk], db.argsort(descending=True)[:topk]
    sub = f_ab[ta][:, tb].double().cpu().numpy()
    r, c = linear_sum_assignment(sub, maximize=True)
    return float(2 * sub[r, c].sum() / (da[ta].double().sum() + db[tb].double().sum()).item())


def _eig_desc(g: Tensor) -> tuple[Tensor, Tensor]:
    lam, u = torch.linalg.eigh(g.double())
    return lam.flip(0).clamp_min(0), u.flip(1)


def ev_within(g_aa: Tensor) -> Tensor:
    """EV^(a)(r) for r = 1..m_a. Returns (m_a,)."""
    lam, _ = _eig_desc(g_aa)
    return lam.cumsum(0) / lam.sum()


def ev_cross(g_aa: Tensor, g_sa: Tensor, g_ss_trace: float, rel_tol: float = 1e-10) -> Tensor:
    """EV^(a->s)(r) for r = 1..m_a. Directions with eigenvalue below rel_tol * max are
    numerically null and contribute nothing. Returns (m_a,)."""
    lam, u = _eig_desc(g_aa)
    proj = g_sa.double() @ u                                    # (m_s, m_a)
    ok = lam > rel_tol * lam[0]
    per_dir = torch.zeros_like(lam)
    per_dir[ok] = proj[:, ok].square().sum(0) / lam[ok]
    return per_dir.cumsum(0) / g_ss_trace


def effective_rank(g: Tensor) -> float:
    """exp(entropy) of the normalised singular values of X (Gerasimov et al., App. F.1).
    Singular values of X are the square roots of the eigenvalues of its Gram."""
    lam, _ = _eig_desc(g)
    s = lam.sqrt()
    p = s / s.sum()
    p = p[p > 0]
    return torch.exp(-(p * p.log()).sum()).item()


def form_effective_rank(eigvals: Tensor) -> Tensor:
    """Per-latent effective rank of a form from its eigenvalues (Dooms et al., App. H):
    (sum |lam|)^2 / sum lam^2. `eigvals` is (m, d)."""
    a = eigvals.abs().double()
    return a.sum(-1).square() / a.square().sum(-1).clamp_min(1e-300)


def random_subspace_ev(r: Tensor | int, ambient_dim: int):
    """Expected EV of a uniformly random r-dimensional subspace of the ambient space."""
    return r / ambient_dim


def subsample(ids: Tensor, size: int, generator: torch.Generator) -> Tensor:
    return ids[torch.randperm(len(ids), generator=generator)[:size]]
