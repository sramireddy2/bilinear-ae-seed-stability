"""NMSE vs L0 for a bilinear autoencoder whose latents are switched off after training.

    python scripts/posthoc.py --ae W/composite-... --eval DATA/eval --stats DATA/cache-tail --out runs/phase2/NAME.json

Per-latent standard deviations come from `--stats` (training-cache tail tokens), not from the
evaluation set, so the thresholds are fixed before the evaluation tokens are seen.
Curves are produced for both "off" conventions (b_i = -offset_i, and 0), for thresholds in
units of the latent's standard deviation, and for an exact per-token top-k.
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

TAUS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
KS = [8, 16, 32, 64, 128, 256, 512, 1024, 2048]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae", required=True, type=pathlib.Path)
    ap.add_argument("--eval", required=True, type=pathlib.Path)
    ap.add_argument("--stats", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from autoencoders import Autoencoder

    from seedstab import evaluate as ev
    from seedstab.forms import Bilinear, bilinear_gram, sym_gram

    ae = Autoencoder.from_path(args.ae).float().to(args.device)
    acts = load_file(str(args.eval / "eval.safetensors"))["acts"].float()[: args.max_tokens]
    stats = load_file(str(args.stats / "eval.safetensors"))["acts"].float()
    with torch.no_grad():
        z = torch.cat([ae.encode(stats[i:i + args.batch].to(args.device)).cpu() for i in range(0, len(stats), args.batch)])
    sigma = z.double().std(0).float()
    w = Bilinear.from_ae(ae, device=args.device)
    plain, trans = bilinear_gram(w, w)
    rows = []
    for decoder, K in (("as_trained", plain), ("symmetrised", sym_gram(plain, trans))):
        for off_mode in ("offset", "zero"):
            for r in ev.posthoc_curve(ae, acts, sigma, taus=TAUS, ks=KS, off_mode=off_mode, K=K,
                                      batch=args.batch, device=args.device):
                rows.append({"decoder": decoder, **r})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "autoencoder": str(args.ae), "config": json.loads((args.ae / "config.json").read_text()),
        "eval_set": str(args.eval), "stats_set": str(args.stats), "tokens": len(acts),
        "stats_tokens": len(stats), "rows": rows}, indent=2))
    for r in rows:
        if r["decoder"] == "as_trained" and r["off_mode"] == "offset":
            print(f"{r['mode']:>5} {r['value']:>7}  L0 {r['l0']['mean']:8.1f}  NMSE {r['nmse_product']['mean']:.4f}")


if __name__ == "__main__":
    main()
