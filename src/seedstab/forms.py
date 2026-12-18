"""Gram matrices between the latents of two autoencoders, without building d x d forms.

Bilinear latent i of a run is the matrix W_i = sum_j C[i, j] * outer(l_j, r_j), with
l_j, r_j the rows of L, R (h x d) and C (k x h). Its activation x^T W_i x depends only on
the symmetric part of W_i, so latents are compared through their symmetric parts.

For two runs (L, R, C) and (L', R', C'):

    plain[i, m] = <W_i, W'_m>      = C  [(L L'^T) * (R R'^T)]  C'^T
    trans[i, m] = <W_i, W'_m^T>    = C  [(L R'^T) * (R L'^T)]  C'^T
    sym[i, m]   = <sym W_i, sym W'_m> = (plain + trans) / 2

(`*` is the entrywise product.) The h x h' middle matrix is built in row chunks.

For a vector SAE the latents are decoder columns and the Gram is the ordinary one.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Bilinear:
    """Weights of one bilinear autoencoder. `C` may be dense or a sparse CSR tensor."""
    L: Tensor  # (h, d)
    R: Tensor  # (h, d)
    C: Tensor  # (k, h)

    @property
    def k(self) -> int:
        return self.C.shape[0]

    @property
    def h(self) -> int:
        return self.L.shape[0]

    @staticmethod
    def from_ae(ae, dtype=torch.float32, device=None, sparse_below: float = 0.05) -> "Bilinear":
        """From the authors' Composite / Quadratic / Primitive classes.

        Primitive (atomic) has no C: the latents are the hidden units, C = identity.
        C is stored sparse when its fraction of nonzeros is below `sparse_below`.
        """
        L = ae.left.weight.detach().to(device=device, dtype=dtype)
        R = ae.right.weight.detach().to(device=device, dtype=dtype)
        if hasattr(ae, "down"):
            C = ae.down.weight.detach().to(device=device, dtype=dtype)
            if (C != 0).float().mean().item() < sparse_below:
                C = C.to_sparse_csr()
        else:
            n = L.shape[0]
            idx = torch.arange(n, device=L.device)
            C = torch.sparse_coo_tensor(torch.stack([idx, idx]), torch.ones(n, dtype=dtype, device=L.device),
                                        (n, n)).to_sparse_csr()
        return Bilinear(L, R, C)


def _cols(C: Tensor, lo: int, hi: int) -> Tensor:
    """(k, hi - lo) slice of the columns of C: dense for dense C, sparse COO for sparse C."""
    if C.layout == torch.strided:
        return C[:, lo:hi]
    coo = C.to_sparse_coo().coalesce()
    r, c = coo.indices()
    keep = (c >= lo) & (c < hi)
    return torch.sparse_coo_tensor(torch.stack([r[keep], c[keep] - lo]), coo.values()[keep],
                                   (C.shape[0], hi - lo)).coalesce()


def _left_mul(Ca: Tensor, T: Tensor) -> Tensor:
    """Ca @ T for Ca (k, n) dense or sparse and dense T (n, k')."""
    return Ca @ T if Ca.layout == torch.strided else torch.sparse.mm(Ca, T)


def _right_mul(M: Tensor, Cp: Tensor) -> Tensor:
    """M @ Cp^T for dense M (b, h') and Cp (k', h') dense or sparse."""
    if Cp.layout == torch.strided:
        return M @ Cp.T
    return (Cp @ M.T).T


@torch.no_grad()
def bilinear_gram(a: Bilinear, b: Bilinear, chunk: int = 2048) -> tuple[Tensor, Tensor]:
    """(plain, trans) Gram matrices, each (k_a, k_b). See the module docstring."""
    plain = torch.zeros(a.k, b.k, dtype=a.L.dtype, device=a.L.device)
    trans = torch.zeros_like(plain)
    for lo in range(0, a.h, chunk):
        hi = min(lo + chunk, a.h)
        Ca = _cols(a.C, lo, hi)                                   # (k_a, n)
        La, Ra = a.L[lo:hi], a.R[lo:hi]
        m_plain = (La @ b.L.T) * (Ra @ b.R.T)                     # (n, h_b)
        m_trans = (La @ b.R.T) * (Ra @ b.L.T)
        plain += _left_mul(Ca, _right_mul(m_plain, b.C))
        trans += _left_mul(Ca, _right_mul(m_trans, b.C))
    return plain, trans


def sym_gram(plain: Tensor, trans: Tensor) -> Tensor:
    """Gram of the symmetric parts."""
    return 0.5 * (plain + trans)


def cosine(gram_ab: Tensor, diag_a: Tensor, diag_b: Tensor, eps: float = 1e-12) -> Tensor:
    """Cosine matrix from a cross Gram and the two runs' own squared norms.

    Latents whose squared norm is below `eps` (dead forms) get cosine 0 with everything.
    """
    na = diag_a.clamp_min(0).sqrt()
    nb = diag_b.clamp_min(0).sqrt()
    out = gram_ab / (na[:, None] * nb[None, :]).clamp_min(eps)
    out[na < eps ** 0.5] = 0
    out[:, nb < eps ** 0.5] = 0
    return out


@torch.no_grad()
def explicit_forms(a: Bilinear) -> Tensor:
    """Dense (k, d, d) forms W_i. Tiny sizes only: used by tests and spectra."""
    C = a.C.to_dense() if a.C.layout != torch.strided else a.C
    return torch.einsum("kj,ja,jb->kab", C, a.L, a.R)


@torch.no_grad()
def forms_chunk(a: Bilinear, ids: Tensor, symmetric: bool = True) -> Tensor:
    """Dense (m, d, d) forms for the latents in `ids`."""
    C = _rows(a.C, ids)
    used = C.abs().sum(0) > 0
    W = torch.einsum("kj,ja,jb->kab", C[:, used], a.L[used], a.R[used])
    return 0.5 * (W + W.transpose(-1, -2)) if symmetric else W


def _rows(C: Tensor, ids: Tensor) -> Tensor:
    """Dense (m, h) rows of C (dense or sparse)."""
    if C.layout == torch.strided:
        return C[ids]
    return C.to_sparse_coo().index_select(0, ids.to(C.device)).to_dense()


def sae_gram(dec_a: Tensor, dec_b: Tensor) -> Tensor:
    """Gram of SAE decoder directions. `dec` is (d, k) with latents as columns."""
    return dec_a.T @ dec_b
