"""Reconstruction error and sparsity measures computed the same way for both model types.

Sign convention for the learned offset. The authors' loss takes the Hoyer density of
`latent + offset` (autoencoders/base.py, `loss_fn`). The paper writes `z_i - b_i`, so
b_i = -offset_i: a bilinear latent's "off" value is -offset_i, not 0.

Reconstruction error of a bilinear autoencoder. The tied decoder gives
X_hat = sum_i z_i W_i with the *unsymmetrised* W_i = sum_j C_ij l_j r_j^T, and the training
loss is ||X_hat - x x^T||^2 / ||x||^4 = (z^T K z - 2 z.z + ||x||^4) / ||x||^4 with
K = plain Gram. Because x x^T is symmetric, the antisymmetric part of X_hat is pure error:

    ||X_hat - X||^2 = ||sym(X_hat) - X||^2 + ||antisym(X_hat)||^2.

Replacing K by the Gram of symmetric parts gives the error of the symmetrised decoder,
which is never larger. Both are reported.

For edited latents z~ (thresholded), <X_hat(z~), X> = z~ . z, where z is the unedited
encoder output, because <W_i, x x^T> = z_i.
"""
from __future__ import annotations

import torch
from torch import Tensor


def hoyer_density(x: Tensor, dim: int) -> Tensor:
    """(||x||_1 / ||x||_2 - 1) / (sqrt(n) - 1): 0 for one-hot, 1 for uniform magnitude.
    An all-zero slice is returned as NaN (it has no density) so callers must decide."""
    n = x.shape[dim]
    l1, l2 = x.abs().sum(dim), x.square().sum(dim).sqrt()
    out = (l1 / l2 - 1.0) / (n ** 0.5 - 1.0)
    return torch.where(l2 > 0, out, torch.full_like(out, float("nan")))


def bilinear_nmse(z_edit: Tensor, z: Tensor, x_sq: Tensor, K: Tensor) -> Tensor:
    """Per-token product-space NMSE of the reconstruction sum_i z_edit_i W_i.

    z_edit, z: (n, k). x_sq: (n,) = ||x||^2. K: (k, k) Gram of the forms used to decode
    (plain Gram for the model as trained, symmetric Gram for the symmetrised decoder).
    """
    recon_sq = ((z_edit @ K) * z_edit).sum(-1)
    cross = (z_edit * z).sum(-1)
    target = x_sq.square()
    return (recon_sq - 2 * cross + target) / target.clamp_min(1e-12)


def product_nmse(s: Tensor, n: Tensor) -> Tensor:
    """Dooms et al. App. F, Eq. 9 (exact, per token). s = ||x_hat - x||^2 / ||x||^2,
    n = ||x_hat||^2 / ||x||^2. Returns ||x_hat x_hat^T - x x^T||^2 / ||x||^4."""
    return 0.5 * (1 - n) ** 2 + s * (1 + n) - 0.5 * s ** 2


def sae_errors(x: Tensor, x_hat: Tensor) -> dict[str, Tensor]:
    """Per-token vector NMSE and its exact product-space counterpart."""
    xs = x.square().sum(-1).clamp_min(1e-12)
    s = (x_hat - x).square().sum(-1) / xs
    n = x_hat.square().sum(-1) / xs
    return {"vector": s, "product": product_nmse(s, n)}


def threshold_latents(z: Tensor, off: Tensor, sigma: Tensor, tau: float) -> tuple[Tensor, Tensor]:
    """Keep z_i where |z_i - off_i| > tau * sigma_i, otherwise set it to off_i.
    Returns (z_edit, kept mask). L0 per token is kept.sum(-1)."""
    kept = (z - off).abs() > tau * sigma
    return torch.where(kept, z, off.expand_as(z)), kept


def topk_latents(z: Tensor, off: Tensor, sigma: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Per token, keep the k latents with the largest |z_i - off_i| / sigma_i; set the
    rest to off_i. Gives an exact L0 of k per token."""
    score = (z - off).abs() / sigma.clamp_min(1e-12)
    idx = score.topk(k, dim=-1).indices
    kept = torch.zeros_like(z, dtype=torch.bool).scatter_(-1, idx, True)
    return torch.where(kept, z, off.expand_as(z)), kept
