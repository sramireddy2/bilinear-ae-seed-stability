"""Stability, subspace and sparsity measures against explicit computations."""
import itertools

import pytest
import torch

from seedstab import sparsity as sp
from seedstab import stability as st
from seedstab import subspace as ss
from seedstab.forms import bilinear_gram, explicit_forms, sym_gram

TOL = 1e-9


# ---------------------------------------------------------------- stability

def test_p_hat_and_fractions():
    # 3 other runs, 4 anchor latents: reappears in 3, 2, 0, 3 of them at theta = 0.7
    best = torch.tensor([[0.9, 0.8, 0.1, 0.70],
                         [0.8, 0.2, 0.2, 0.71],
                         [0.7, 0.9, 0.3, 0.99]])
    p = st.p_hat(best, 0.7)
    assert torch.allclose(p, torch.tensor([1.0, 2 / 3, 0.0, 1.0]))
    f = st.fractions(p)
    assert f["stable"] == 0.5 and f["unstable"] == 0.25
    rows = st.sweep(best, [0.3, 0.95])
    assert rows[0]["stable"] >= rows[1]["stable"] and rows[0]["unstable"] <= rows[1]["unstable"]


def test_hungarian_matches_brute_force(gen):
    cos = torch.rand(5, 5, generator=gen)
    best_total = max(sum(cos[i, p[i]].item() for i in range(5)) for p in itertools.permutations(range(5)))
    assert st.hungarian(cos).sum().item() == pytest.approx(best_total, abs=1e-12)


def test_hungarian_is_one_to_one_where_max_match_is_not():
    # both anchors prefer column 0; one-to-one forces anchor 1 onto column 1
    cos = torch.tensor([[0.95, 0.10], [0.90, 0.20]])
    assert torch.allclose(st.best_match(cos), torch.tensor([0.95, 0.90]))
    assert torch.allclose(st.hungarian(cos), torch.tensor([0.95, 0.20]))
    assert st.match_iou(st.best_match(cos), st.hungarian(cos), 0.7) == 0.5


# ---------------------------------------------------------------- subspace

def _explicit_ev(Xa, Xs, r):
    _, _, Vt = torch.linalg.svd(Xa, full_matrices=False)
    P = Vt[:r].T @ Vt[:r]
    return ((Xs @ P).square().sum() / Xs.square().sum()).item()


def test_ev_cross_matches_explicit_svd(gen):
    Xa, Xs = torch.randn(7, 20, generator=gen), torch.randn(9, 20, generator=gen)
    ev = ss.ev_cross(Xa @ Xa.T, Xs @ Xa.T, (Xs @ Xs.T).trace().item())
    for r in (1, 3, 7):
        assert ev[r - 1].item() == pytest.approx(_explicit_ev(Xa, Xs, r), abs=1e-10)


def test_ev_cross_of_a_run_with_itself_is_ev_within(gen):
    X = torch.randn(6, 15, generator=gen)
    G = X @ X.T
    assert torch.allclose(ss.ev_cross(G, G, G.trace().item()), ss.ev_within(G), atol=1e-10)
    assert ss.ev_within(G)[-1].item() == pytest.approx(1.0)


def test_ev_cross_same_span_different_basis_is_one(gen):
    """Run s holds different latents spanning the same subspace: no latent matches, yet
    the full-rank cross EV is 1. This is the 'unstable latents, reproducible subspace' case."""
    Xa = torch.randn(5, 30, generator=gen)
    Xs = torch.randn(8, 5, generator=gen) @ Xa
    ev = ss.ev_cross(Xa @ Xa.T, Xs @ Xa.T, (Xs @ Xs.T).trace().item())
    assert ev[-1].item() == pytest.approx(1.0, abs=1e-9)


def test_ev_cross_rank_deficient_anchor_is_finite(gen):
    Xa = torch.randn(3, 10, generator=gen)
    Xa = torch.cat([Xa, Xa[:1] + Xa[1:2]])                      # 4 latents, rank 3
    Xs = torch.randn(4, 10, generator=gen)
    ev = ss.ev_cross(Xa @ Xa.T, Xs @ Xa.T, (Xs @ Xs.T).trace().item())
    assert torch.isfinite(ev).all() and ev[-1].item() == pytest.approx(_explicit_ev(Xa, Xs, 3), abs=1e-8)


def test_random_subspace_ev_is_r_over_dim(gen):
    D, r, m = 40, 8, 6
    vals = []
    for _ in range(400):
        Xa, Xs = torch.randn(r, D, generator=gen), torch.randn(m, D, generator=gen)
        vals.append(_explicit_ev(Xa, Xs, r))
    assert sum(vals) / len(vals) == pytest.approx(ss.random_subspace_ev(r, D), abs=0.01)


def test_effective_rank(gen):
    q, _ = torch.linalg.qr(torch.randn(12, 5, generator=gen))
    assert ss.effective_rank(q.T @ q) == pytest.approx(5.0, abs=1e-8)      # 5 orthonormal rows
    v = torch.randn(1, 12, generator=gen)
    assert ss.effective_rank(v.repeat(5, 1) @ v.repeat(5, 1).T) == pytest.approx(1.0, abs=1e-6)


def test_form_effective_rank():
    lam = torch.tensor([[1.0, 0, 0, 0], [1.0, -1.0, 1.0, -1.0], [3.0, 0.0, 0.0, 0.0]])
    assert torch.allclose(ss.form_effective_rank(lam), torch.tensor([1.0, 4.0, 1.0]))


def test_sim_f_against_explicit_operator(tiny, gen):
    """Eq. 5 with K = sum_i vec(W_i) vec(W_i)^T built explicitly on the product space."""
    a, b = tiny(), tiny(k=5)
    Wa, Wb = (0.5 * (W + W.transpose(-1, -2)) for W in (explicit_forms(a), explicit_forms(b)))
    Ka = torch.einsum("iab,icd->abcd", Wa, Wa).reshape(64, 64)
    Kb = torch.einsum("iab,icd->abcd", Wb, Wb).reshape(64, 64)
    want = 2 * (Ka * Kb).sum() / (Ka.square().sum() + Kb.square().sum())
    want_alt = 1 - (Ka - Kb).square().sum() / (Ka.square().sum() + Kb.square().sum())
    f = {k: sym_gram(*bilinear_gram(x, y)) for k, (x, y) in {"ab": (a, b), "aa": (a, a), "bb": (b, b)}.items()}
    got = ss.sim_f(f["ab"], f["aa"], f["bb"])
    assert got["paper_eq5"] == pytest.approx(want.item(), abs=1e-10)
    assert got["paper_eq5"] == pytest.approx(want_alt.item(), abs=1e-10)
    assert got["code_unsquared"] > got["paper_eq5"]             # the two definitions differ


def test_sim_f_identical_and_permuted(tiny, gen):
    a = tiny()
    f = sym_gram(*bilinear_gram(a, a))
    perm = torch.randperm(a.k, generator=gen)
    for cross in (f, f[:, perm]):
        got = ss.sim_f(cross, f, f)
        assert got["paper_eq5"] == pytest.approx(1.0) and got["code_unsquared"] == pytest.approx(1.0)


# ---------------------------------------------------------------- sparsity and error

def test_hoyer_limits_and_authors_definition():
    n = 50
    onehot = torch.zeros(n); onehot[3] = -2.0
    assert sp.hoyer_density(onehot, 0).item() == pytest.approx(0.0, abs=1e-12)
    assert sp.hoyer_density(torch.full((n,), 0.7), 0).item() == pytest.approx(1.0)
    assert torch.isnan(sp.hoyer_density(torch.zeros(n), 0))
    from autoencoders.base import density
    x = torch.randn(30, 7, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(sp.hoyer_density(x, 0), density(x, dim=0), atol=1e-12)
    assert torch.allclose(sp.hoyer_density(x, 1), density(x, dim=1), atol=1e-12)


def _explicit_nmse(W, z_edit, x):
    X = torch.einsum("na,nb->nab", x, x)
    Xhat = torch.einsum("nk,kab->nab", z_edit, W)
    return (Xhat - X).square().sum((-1, -2)) / X.square().sum((-1, -2))


def test_bilinear_nmse_matches_explicit(tiny, gen):
    a = tiny()
    x = torch.randn(11, 8, generator=gen)
    W = explicit_forms(a)
    Wsym = 0.5 * (W + W.transpose(-1, -2))
    z = torch.einsum("na,kab,nb->nk", x, W, x)
    plain, trans = bilinear_gram(a, a)
    xs = x.square().sum(-1)
    assert torch.allclose(sp.bilinear_nmse(z, z, xs, plain), _explicit_nmse(W, z, x), atol=TOL)
    e_sym = sp.bilinear_nmse(z, z, xs, sym_gram(plain, trans))
    assert torch.allclose(e_sym, _explicit_nmse(Wsym, z, x), atol=TOL)
    assert (e_sym <= sp.bilinear_nmse(z, z, xs, plain) + 1e-12).all()   # symmetrising never hurts
    # edited latents: the cross term uses the unedited z
    off = torch.randn(a.k, generator=gen) * 0.1
    z_edit, kept = sp.threshold_latents(z, off, z.std(0), 1.0)
    assert 0 < kept.float().mean() < 1
    assert torch.allclose(sp.bilinear_nmse(z_edit, z, xs, plain), _explicit_nmse(W, z_edit, x), atol=TOL)


def test_bilinear_nmse_matches_authors_loss():
    """Same number as the authors' `reconstruction` triple for their Composite class."""
    pytest.importorskip("quimb")
    from autoencoders import Autoencoder
    from seedstab.forms import Bilinear

    torch.manual_seed(0)
    ae = Autoencoder.from_config("composite", layer=0, d_model=8, d_hidden=16, d_latent=6, tiles=4).double()
    x = torch.randn(13, 8)
    z = ae.encode(x)
    recon_sq, cross, target = ae.reconstruction(z, x)
    theirs = (recon_sq - 2 * cross + target) / target
    plain, _ = bilinear_gram(*(Bilinear.from_ae(ae, dtype=torch.float64),) * 2)
    assert torch.allclose(sp.bilinear_nmse(z, z, x.square().sum(-1), plain), theirs, atol=1e-9)


def test_product_nmse_matches_explicit(gen):
    x, xh = torch.randn(9, 6, generator=gen), torch.randn(9, 6, generator=gen)
    X, Xh = (torch.einsum("na,nb->nab", v, v) for v in (x, xh))
    want = (Xh - X).square().sum((-1, -2)) / X.square().sum((-1, -2))
    got = sp.sae_errors(x, xh)
    assert torch.allclose(got["product"], want, atol=1e-10)
    assert torch.allclose(got["vector"], (xh - x).square().sum(-1) / x.square().sum(-1), atol=1e-12)


def test_threshold_and_topk_counts(gen):
    z = torch.randn(20, 12, generator=gen)
    off = torch.randn(12, generator=gen) * 0.2
    sigma = (z - off).std(0)
    for tau in (0.0, 0.5, 2.0):
        z_edit, kept = sp.threshold_latents(z, off, sigma, tau)
        assert torch.equal(kept, (z - off).abs() > tau * sigma)
        assert torch.equal(z_edit[kept], z[kept]) and torch.equal(z_edit[~kept], off.expand_as(z)[~kept])
    z_edit, kept = sp.topk_latents(z, off, sigma, 3)
    assert (kept.sum(-1) == 3).all()
    assert torch.equal(z_edit[~kept], off.expand_as(z)[~kept])
    # tau = infinity turns every latent off: reconstruction from offsets alone
    _, kept = sp.threshold_latents(z, off, sigma, float("inf"))
    assert kept.sum() == 0
