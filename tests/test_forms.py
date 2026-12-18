"""The Gram shortcut against explicit d x d forms, to 1e-5 or better (plan, section 7)."""
import pytest
import torch

from seedstab.forms import Bilinear, bilinear_gram, cosine, explicit_forms, forms_chunk, sym_gram

TOL = 1e-9


def _sym(W):
    return 0.5 * (W + W.transpose(-1, -2))


@pytest.mark.parametrize("sparse_a,sparse_b", [(False, False), (True, True), (True, False)])
@pytest.mark.parametrize("chunk", [3, 16, 1000])
def test_gram_matches_explicit(tiny, sparse_a, sparse_b, chunk):
    a, b = tiny(sparse=sparse_a), tiny(k=5, h=12, sparse=sparse_b)
    Wa, Wb = explicit_forms(a), explicit_forms(b)
    plain, trans = bilinear_gram(a, b, chunk=chunk)
    assert torch.allclose(plain, torch.einsum("iab,mab->im", Wa, Wb), atol=TOL)
    assert torch.allclose(trans, torch.einsum("iab,mba->im", Wa, Wb), atol=TOL)
    assert torch.allclose(sym_gram(plain, trans), torch.einsum("iab,mab->im", _sym(Wa), _sym(Wb)), atol=TOL)


def test_activation_depends_only_on_symmetric_part(tiny, gen):
    a = tiny()
    x = torch.randn(8, generator=gen)
    W = explicit_forms(a)
    z = torch.einsum("a,kab,b->k", x, W, x)
    assert torch.allclose(z, torch.einsum("a,kab,b->k", x, _sym(W), x), atol=TOL)
    assert torch.allclose(z, (a.C @ ((a.L @ x) * (a.R @ x))), atol=TOL)


def test_transposed_run_is_the_same_under_sym_but_not_plain(tiny):
    """Swapping L and R transposes every form: same latents, different antisymmetric part.
    The symmetric cosine sees a perfect match; the plain cosine undercounts it."""
    a = tiny()
    b = Bilinear(a.R, a.L, a.C)
    paa, taa = bilinear_gram(a, a)
    pab, tab = bilinear_gram(a, b)
    pbb, tbb = bilinear_gram(b, b)
    s_aa, s_ab, s_bb = sym_gram(paa, taa), sym_gram(pab, tab), sym_gram(pbb, tbb)
    cos_sym = cosine(s_ab, s_aa.diag(), s_bb.diag())
    cos_plain = cosine(pab, paa.diag(), pbb.diag())
    assert torch.allclose(cos_sym.diag(), torch.ones(a.k), atol=1e-9)
    assert (cos_plain.diag() < 0.999).all()


def test_gauge_invariance(tiny, gen):
    """Rescaling l_j by s_j and r_j by 1/s_j, flipping both signs, and permuting hidden
    units (with C's columns) leave every form, hence the Gram, unchanged."""
    a, b = tiny(), tiny()
    s = torch.rand(a.h, generator=gen) + 0.5
    sign = torch.where(torch.rand(a.h, generator=gen) < 0.5, -1.0, 1.0)
    perm = torch.randperm(a.h, generator=gen)
    a2 = Bilinear((a.L * (s * sign)[:, None])[perm], (a.R * (sign / s)[:, None])[perm], a.C[:, perm])
    for x, y in zip(bilinear_gram(a, b), bilinear_gram(a2, b)):
        assert torch.allclose(x, y, atol=TOL)


def test_latent_permutation_permutes_gram(tiny, gen):
    a, b = tiny(), tiny()
    perm = torch.randperm(a.k, generator=gen)
    a2 = Bilinear(a.L, a.R, a.C[perm])
    assert torch.allclose(bilinear_gram(a2, b)[0], bilinear_gram(a, b)[0][perm], atol=TOL)


def test_forms_chunk(tiny):
    for sparse in (False, True):
        a = tiny(sparse=sparse)
        ids = torch.tensor([4, 0, 2])
        W = explicit_forms(a)[ids]
        assert torch.allclose(forms_chunk(a, ids, symmetric=False), W, atol=TOL)
        assert torch.allclose(forms_chunk(a, ids), _sym(W), atol=TOL)


def test_cosine_handles_dead_latents():
    g = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    c = cosine(g, g.diag(), g.diag())
    assert c[0, 0] == 1 and c[1].abs().sum() == 0 and torch.isfinite(c).all()


def test_matches_authors_tensor_network():
    """Our symmetric Gram equals the authors' `analysis.similarity.cross`, which contracts
    the polarised (symmetric) forms. So their implementation does symmetrise."""
    pytest.importorskip("quimb")
    from analysis.similarity import cross
    from autoencoders import Autoencoder

    torch.manual_seed(0)
    kw = dict(layer=0, d_model=8, d_hidden=16, d_latent=6, tiles=4)
    a, b = (Autoencoder.from_config("composite", **kw).double() for _ in range(2))
    for ae in (a, b):                                           # make L != R structure non-trivial
        ae.down.weight.data = torch.randn_like(ae.down.weight)
    theirs = cross(a, b)
    plain, trans = bilinear_gram(Bilinear.from_ae(a, dtype=torch.float64), Bilinear.from_ae(b, dtype=torch.float64))
    assert torch.allclose(theirs, sym_gram(plain, trans), atol=1e-9)
    assert not torch.allclose(theirs, plain, atol=1e-3)
