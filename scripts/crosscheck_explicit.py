"""Full-size check of the reconstruction error by three routes, in float64.

    python scripts/crosscheck_explicit.py --ae W/composite-... --eval DATA/eval --tokens 32

1. explicit: build the d x d reconstruction X_hat = L^T diag(C^T z) R for each token and
   take ||X_hat - x x^T||_F^2 / ||x||^4 directly (no kernel shortcut at all);
2. ours: the Gram shortcut used everywhere in this repository;
3. authors: their `reconstruction` method (tile-wise einsum).
Prints the three means and the largest per-token disagreement.
"""
import argparse
import json
import pathlib
import sys

import torch
from safetensors.torch import load_file

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "manifolds" / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae", required=True, type=pathlib.Path)
    ap.add_argument("--eval", required=True, type=pathlib.Path)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from autoencoders import Autoencoder

    from seedstab import sparsity as sp
    from seedstab.forms import Bilinear, bilinear_gram

    acts = load_file(str(args.eval / "eval.safetensors"))["acts"]
    g = torch.Generator().manual_seed(1)
    x = acts[torch.randperm(len(acts), generator=g)[: args.tokens]].to(args.device, torch.float64)
    ae = Autoencoder.from_path(args.ae).to(args.device).double()
    with torch.no_grad():
        z = ae.encode(x)
        L, R = ae.left.weight, ae.right.weight
        C = ae.down.weight if hasattr(ae, "down") else None
        explicit = []
        for i in range(0, len(x), 4):
            zi, xi = z[i:i + 4], x[i:i + 4]
            gi = zi @ C if C is not None else zi                       # (n, h): weight on each l_j r_j^T
            xhat = torch.einsum("nh,ha,hb->nab", gi, L, R)
            target = torch.einsum("na,nb->nab", xi, xi)
            explicit.append((xhat - target).square().sum((1, 2)) / xi.square().sum(-1).square())
        explicit = torch.cat(explicit)
        w = Bilinear.from_ae(ae, dtype=torch.float64, device=args.device)
        ours = sp.bilinear_nmse(z, z, x.square().sum(-1), bilinear_gram(w, w)[0])
        recon_sq, cross, target = ae.reconstruction(z, x)
        theirs = (recon_sq - 2 * cross + target) / target.clamp_min(1e-6)
    out = {"autoencoder": str(args.ae), "tokens": len(x), "dtype": "float64",
           "explicit_mean": explicit.mean().item(), "ours_mean": ours.mean().item(),
           "authors_mean": theirs.mean().item(),
           "max_abs_diff_ours_vs_explicit": (ours - explicit).abs().max().item(),
           "max_abs_diff_authors_vs_explicit": (theirs - explicit).abs().max().item(),
           "max_abs_diff_ours_vs_authors": (ours - theirs).abs().max().item()}
    print(json.dumps(out, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
