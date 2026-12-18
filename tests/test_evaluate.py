"""End-to-end evaluation on the authors' classes at tiny size, against explicit sums."""
import pytest
import torch

pytest.importorskip("quimb")
from autoencoders import Autoencoder  # noqa: E402

from seedstab import evaluate as ev  # noqa: E402
from seedstab import sparsity as sp  # noqa: E402
from seedstab.forms import Bilinear, bilinear_gram, explicit_forms  # noqa: E402

D64 = torch.float64


def _composite():
    torch.manual_seed(0)
    ae = Autoencoder.from_config("composite", layer=0, d_model=8, d_hidden=16, d_latent=6, tiles=4, hoyer=0.3).double()
    ae.offset.data = torch.randn(6) * 0.05
    return ae


def test_eval_bilinear_matches_authors_loss_terms():
    ae, x = _composite(), torch.randn(40, 8)
    summary, t = ev.eval_bilinear(ae, x, batch=20, dtype=D64)
    z = ae.encode(x)
    recon_sq, cross, target = ae.reconstruction(z, x)
    assert summary["nmse_product_as_trained"]["mean"] == pytest.approx(((recon_sq - 2 * cross + target) / target).mean().item(), abs=1e-10)
    assert summary["nmse_product_symmetrised_decoder"]["mean"] <= summary["nmse_product_as_trained"]["mean"] + 1e-12
    # per-batch Hoyer density: the authors' training metric, averaged over the two batches
    from autoencoders.base import density
    want = torch.stack([density(ae.encode(x[i:i + 20]) + ae.offset, dim=0).mean() for i in (0, 20)]).mean()
    assert summary["hoyer_latent_batch"]["alive_only"] == pytest.approx(want.item(), abs=1e-10)
    assert torch.allclose(t["off"].double(), -ae.offset.detach(), atol=1e-6)
    assert torch.allclose(t["latent_std"].double(), z.std(0, unbiased=False), atol=1e-5)


def test_eval_topk_matches_explicit():
    torch.manual_seed(1)
    ae = Autoencoder.from_config("topk", layer=0, d_model=8, d_latent=12, k=3).double()
    ae.decoder.weight.data += 0.1 * torch.randn_like(ae.decoder.weight)
    x = torch.randn(30, 8)
    summary, t = ev.eval_topk(ae, x, batch=10, dtype=D64)
    f = ae.encode(x)
    xh = ae.decoder(f)
    assert summary["l0"]["mean"] == pytest.approx(3.0)
    assert summary["nmse_vector"]["mean"] == pytest.approx(((xh - x).square().sum(-1) / x.square().sum(-1)).mean().item(), abs=1e-12)
    X, Xh = (torch.einsum("na,nb->nab", v, v) for v in (x, xh))
    assert summary["nmse_product"]["mean"] == pytest.approx(((Xh - X).square().sum((-1, -2)) / X.square().sum((-1, -2))).mean().item(), abs=1e-10)
    assert summary["never_fired"] == int(((f != 0).sum(0) == 0).sum())
    assert torch.allclose(t["fire_rate"].double(), (f != 0).double().mean(0), atol=1e-6)


@pytest.mark.parametrize("off_mode", ["offset", "zero"])
def test_posthoc_curve_matches_explicit(off_mode):
    ae, x = _composite(), torch.randn(25, 8)
    w = Bilinear.from_ae(ae, dtype=D64)
    plain, _ = bilinear_gram(w, w)
    z = ae.encode(x)
    b = -ae.offset.detach()
    sigma = z.std(0, unbiased=False)
    rows = ev.posthoc_curve(ae, x, sigma, taus=[0.0, 0.7], ks=[2], off_mode=off_mode, K=plain, batch=10, dtype=D64)
    W = explicit_forms(w)
    X = torch.einsum("na,nb->nab", x, x)
    fill = b if off_mode == "offset" else torch.zeros_like(b)
    for row in rows:
        if row["mode"] == "tau":
            kept = (z - b).abs() > row["value"] * sigma
        else:
            kept = torch.zeros_like(z, dtype=torch.bool).scatter_(-1, ((z - b).abs() / sigma).topk(2, -1).indices, True)
        z_edit = torch.where(kept, z, fill.expand_as(z))
        Xh = torch.einsum("nk,kab->nab", z_edit, W)
        want = ((Xh - X).square().sum((-1, -2)) / X.square().sum((-1, -2))).mean().item()
        assert row["nmse_product"]["mean"] == pytest.approx(want, abs=1e-9)
        assert row["l0"]["mean"] == pytest.approx(kept.sum(-1).double().mean().item())
    # tau = 0 keeps everything, so it reproduces the unedited error
    full = sp.bilinear_nmse(z, z, x.square().sum(-1), plain).mean().item()
    assert rows[0]["nmse_product"]["mean"] == pytest.approx(full, abs=1e-9)
    assert rows[2]["l0"]["mean"] == 2.0
