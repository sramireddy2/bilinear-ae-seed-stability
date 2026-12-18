"""Evaluate one autoencoder on a fixed activation set: reconstruction error and sparsity.

Works on the authors' classes (`autoencoders.Composite`, `Quadratic`, `Primitive`, `TopK`).
All arithmetic is in float32 or float64 regardless of the dtype the weights were trained in.

Per-latent Hoyer density depends on the number of tokens n through its normalisation, and
the paper computes it per training batch of 8,192 tokens. `hoyer_latent_batch` follows that
(mean over batches of `batch` tokens); `hoyer_latent_all` uses the whole set at once.

A latent that is exactly zero on every token has no defined density. Both conventions are
returned: `alive_only` (ignore such latents) and `dead_as_zero` (count them as density 0).
Bilinear latents are never exactly zero, so the two agree there.
"""
from __future__ import annotations

import torch
from torch import Tensor

from seedstab import sparsity as sp
from seedstab.forms import Bilinear, bilinear_gram, sym_gram


def _summ(x: Tensor) -> dict[str, float]:
    x = x.double()
    n = x.numel()
    mean, std = x.mean().item(), (x.std().item() if n > 1 else 0.0)
    return {"mean": mean, "sem": std / n ** 0.5, "n": n}


def _latent_hoyer(dev_batches: list[tuple[Tensor, Tensor, int]], l1: Tensor, l2sq: Tensor, n: int) -> dict:
    out = {}
    per_batch = []
    for b1, b2sq, bn in dev_batches:
        h = (b1 / b2sq.sqrt() - 1) / (bn ** 0.5 - 1)
        per_batch.append(torch.where(b2sq > 0, h, torch.full_like(h, float("nan"))))
    pb = torch.stack(per_batch)                                 # (batches, k)
    whole = (l1 / l2sq.sqrt() - 1) / (n ** 0.5 - 1)
    whole = torch.where(l2sq > 0, whole, torch.full_like(whole, float("nan")))
    for name, h in (("hoyer_latent_batch", pb), ("hoyer_latent_all", whole[None])):
        out[name] = {"alive_only": torch.nanmean(h, dim=1).mean().item(),
                     "dead_as_zero": torch.nan_to_num(h, nan=0.0).mean().item()}
    out["per_latent_hoyer_all"] = whole
    return out


@torch.no_grad()
def eval_bilinear(ae, acts: Tensor, *, batch: int = 8192, device="cpu", dtype=torch.float32,
                  grams: tuple[Tensor, Tensor] | None = None) -> tuple[dict, dict]:
    """Returns (summary, tensors). `tensors` holds per-latent statistics for later use."""
    ae = ae.to(device=device, dtype=dtype)
    w = Bilinear.from_ae(ae, dtype=dtype, device=device)
    plain, trans = grams if grams is not None else bilinear_gram(w, w)
    K_sym = sym_gram(plain, trans)
    off = -ae.offset.detach().to(device=device, dtype=dtype)    # "off" value b_i = -offset_i
    k = w.k

    e_plain, e_sym, hoy_tok, hoy_tok_scaled = [], [], [], []
    l1 = torch.zeros(k, device=device, dtype=torch.float64)
    l2sq, s1, s2 = l1.clone(), l1.clone(), l1.clone()
    dev_batches = []
    form_norm = K_sym.diag().clamp_min(0).sqrt()
    for i in range(0, len(acts), batch):
        x = acts[i:i + batch].to(device=device, dtype=dtype)
        z = ae.encode(x)
        xs = x.square().sum(-1)
        e_plain.append(sp.bilinear_nmse(z, z, xs, plain).cpu())
        e_sym.append(sp.bilinear_nmse(z, z, xs, K_sym).cpu())
        dev = (z - off).double()
        b1, b2 = dev.abs().sum(0), dev.square().sum(0)
        if len(x) == batch:
            dev_batches.append((b1, b2, len(x)))
        l1 += b1; l2sq += b2; s1 += z.double().sum(0); s2 += z.double().square().sum(0)
        hoy_tok.append(sp.hoyer_density(dev, 1).cpu())
        hoy_tok_scaled.append(sp.hoyer_density(dev * form_norm.double(), 1).cpu())
    n = len(acts)
    e_plain, e_sym = torch.cat(e_plain), torch.cat(e_sym)
    mean, var = s1 / n, (s2 / n - (s1 / n) ** 2).clamp_min(0)
    lat = _latent_hoyer(dev_batches or [(l1, l2sq, n)], l1, l2sq, n)
    per_latent = lat.pop("per_latent_hoyer_all")
    summary = {
        "kind": ae.config.kind, "tokens": n, "k": k,
        "nmse_product_as_trained": _summ(e_plain),
        "nmse_product_symmetrised_decoder": _summ(e_sym),
        "antisymmetric_share_of_error": ((e_plain - e_sym).mean() / e_plain.mean()).item(),
        **lat,
        "hoyer_token": _summ(torch.cat(hoy_tok)),
        "hoyer_token_contribution_scaled": _summ(torch.cat(hoy_tok_scaled)),
        "dead_forms": int((form_norm < 1e-6 * form_norm.median()).sum()),
        "latent_hoyer_quantiles": {str(q): torch.nanquantile(per_latent, q).item()
                                   for q in (0.05, 0.25, 0.5, 0.75, 0.9, 0.95)},
        "C_nonzero_fraction": float((ae.down.weight != 0).float().mean()) if hasattr(ae, "down") else 1.0,
    }
    tensors = {"latent_hoyer": per_latent.float().cpu(), "latent_mean": mean.float().cpu(),
               "latent_std": var.sqrt().float().cpu(), "form_norm": form_norm.float().cpu(),
               "off": off.float().cpu()}
    return summary, tensors


@torch.no_grad()
def eval_topk(ae, acts: Tensor, *, batch: int = 8192, device="cpu", dtype=torch.float32) -> tuple[dict, dict]:
    ae = ae.to(device=device, dtype=dtype)
    k = ae.config.d_latent
    dec_norm = ae.decoder.weight.detach().norm(dim=0)           # (k,) column norms
    vec, prod, nrat, l0, hoy_tok, hoy_tok_scaled = [], [], [], [], [], []
    l1 = torch.zeros(k, device=device, dtype=torch.float64)
    l2sq, fires = l1.clone(), l1.clone()
    negatives = 0
    dev_batches = []
    for i in range(0, len(acts), batch):
        x = acts[i:i + batch].to(device=device, dtype=dtype)
        f = ae.encode(x)
        negatives += int((f < 0).sum())
        xh = ae.decode(f) if hasattr(ae, "decode") else ae.decoder(f)
        err = sp.sae_errors(x, xh)
        vec.append(err["vector"].cpu()); prod.append(err["product"].cpu())
        nrat.append((xh.square().sum(-1) / x.square().sum(-1)).cpu())
        l0.append((f != 0).sum(-1).float().cpu())
        fd = f.double()
        b1, b2 = fd.abs().sum(0), fd.square().sum(0)
        if len(x) == batch:
            dev_batches.append((b1, b2, len(x)))
        l1 += b1; l2sq += b2; fires += (f != 0).double().sum(0)
        hoy_tok.append(sp.hoyer_density(fd, 1).cpu())
        hoy_tok_scaled.append(sp.hoyer_density(fd * dec_norm.double(), 1).cpu())
    n = len(acts)
    lat = _latent_hoyer(dev_batches or [(l1, l2sq, n)], l1, l2sq, n)
    per_latent = lat.pop("per_latent_hoyer_all")
    summary = {
        "kind": ae.config.kind, "tokens": n, "k": k, "topk_k": ae.config.k,
        "nmse_vector": _summ(torch.cat(vec)),
        "nmse_product": _summ(torch.cat(prod)),
        "recon_norm_ratio": _summ(torch.cat(nrat)),
        "l0": _summ(torch.cat(l0)),
        **lat,
        "hoyer_token": _summ(torch.cat(hoy_tok)),
        "hoyer_token_contribution_scaled": _summ(torch.cat(hoy_tok_scaled)),
        "never_fired": int((fires == 0).sum()),
        "negative_activation_share": negatives / max(1.0, fires.sum().item()),
    }
    tensors = {"latent_hoyer": per_latent.float().cpu(), "fire_rate": (fires / n).float().cpu(),
               "dec_norm": dec_norm.float().cpu()}
    return summary, tensors


@torch.no_grad()
def posthoc_curve(ae, acts: Tensor, sigma: Tensor, *, taus=(), ks=(), off_mode: str = "offset",
                  K: Tensor, batch: int = 8192, device="cpu", dtype=torch.float32) -> list[dict]:
    """NMSE vs L0 for a bilinear autoencoder with latents switched off after training.

    off_mode "offset": an off latent takes the value b_i = -offset_i (plan, section 5b).
    off_mode "zero":   an off latent takes the value 0, deviation still measured from b_i.
    taus: thresholds in units of each latent's standard deviation (variable L0 per token).
    ks:   per-token top-k by standardised deviation (exact L0 = k).
    `K` is the Gram used to decode (plain = as trained, or symmetric).
    """
    ae = ae.to(device=device, dtype=dtype)
    b = -ae.offset.detach().to(device=device, dtype=dtype)
    fill = b if off_mode == "offset" else torch.zeros_like(b)
    sigma = sigma.to(device=device, dtype=dtype)
    K = K.to(device=device, dtype=dtype)
    settings = [("tau", float(t)) for t in taus] + [("topk", int(k)) for k in ks]
    acc = {s: {"err": [], "l0": []} for s in settings}
    for i in range(0, len(acts), batch):
        x = acts[i:i + batch].to(device=device, dtype=dtype)
        z = ae.encode(x)
        xs = x.square().sum(-1)
        for s in settings:
            if s[0] == "tau":
                kept = (z - b).abs() > s[1] * sigma
            else:
                idx = ((z - b).abs() / sigma.clamp_min(1e-12)).topk(s[1], dim=-1).indices
                kept = torch.zeros_like(z, dtype=torch.bool).scatter_(-1, idx, True)
            z_edit = torch.where(kept, z, fill.expand_as(z))
            acc[s]["err"].append(sp.bilinear_nmse(z_edit, z, xs, K).cpu())
            acc[s]["l0"].append(kept.sum(-1).float().cpu())
    return [{"mode": s[0], "value": s[1], "off_mode": off_mode,
             "nmse_product": _summ(torch.cat(v["err"])), "l0": _summ(torch.cat(v["l0"]))}
            for s, v in acc.items()]
