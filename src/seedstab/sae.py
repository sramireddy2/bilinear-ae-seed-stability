"""A standard TopK SAE, as a fairness check on the paper's baseline.

The paper's baseline (`autoencoders.topk.TopK`) has no bias, no decoder-norm constraint,
takes top-k over raw pre-activations, and is trained with Muon. `TopKStd` follows Gao et al.
(2024) more closely:

    f = topk(relu(W_e (x - b)))        x_hat = W_d f + b

with unit-norm decoder columns (renormalised after every step, gradient projected),
W_e initialised to W_d^T, and b initialised to the mean activation. No auxiliary loss for
dead latents; dead latents are counted and reported instead.

Registered with the authors' registry as kind "topk-std" so `Autoencoder.from_path` loads it
once this module has been imported.
"""
from __future__ import annotations

import torch
from torch import nn

from autoencoders.base import Autoencoder


class TopKStd(Autoencoder, kind="topk-std"):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.k = config.k
        self.encoder = nn.Linear(config.d_model, config.d_latent, bias=False)
        self.decoder = nn.Linear(config.d_latent, config.d_model, bias=False)
        self.bias = nn.Parameter(torch.zeros(config.d_model))
        self.offset = nn.Parameter(torch.zeros(config.d_latent), requires_grad=False)   # unused; keeps the base API
        with torch.no_grad():
            w = torch.randn(config.d_model, config.d_latent)
            self.decoder.weight.copy_(w / w.norm(dim=0, keepdim=True))
            self.encoder.weight.copy_(self.decoder.weight.T)

    def encode(self, x):
        pre = torch.relu(self.encoder(x - self.bias))
        top = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, top.indices, top.values)

    def decode(self, f):
        return self.decoder(f) + self.bias

    def reconstruction(self, latent, x):
        recon = self.decode(latent)
        return recon.square().sum(-1), (recon * x).sum(-1), x.square().sum(-1)

    @torch.no_grad()
    def normalise_decoder(self):
        w = self.decoder.weight
        w.div_(w.norm(dim=0, keepdim=True).clamp_min(1e-12))

    @torch.no_grad()
    def project_decoder_grad(self):
        """Remove the gradient component along each decoder column (stay on the sphere)."""
        w, g = self.decoder.weight, self.decoder.weight.grad
        if g is not None:
            g.sub_((g * w).sum(0, keepdim=True) * w)


def decode(ae, f):
    """x_hat for any vector SAE in the registry (the authors' TopK has no bias)."""
    return ae.decode(f) if hasattr(ae, "decode") else ae.decoder(f)
