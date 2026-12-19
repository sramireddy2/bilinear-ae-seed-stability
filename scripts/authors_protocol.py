"""Score autoencoders exactly as the authors' figures/layers.py does.

    python scripts/authors_protocol.py --cache _activations/... --ae W/run1 W/run2 ... [--out file.json]

Their protocol: first batch of 8,192 tokens from the training cache (as released, their
script asks the cache for 8,192 sequences per batch, which yields nothing; 32 sequences of
256 tokens is the batch the comment in their script describes), model and activations
cast to bfloat16, `canonicalize()`, then the `mse` reported by `loss_fn`. For comparison the
same batch is also scored in float32 without `canonicalize()`.
"""
import argparse
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "manifolds" / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=pathlib.Path)
    ap.add_argument("--ae", required=True, nargs="+", type=pathlib.Path)
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    from autoencoders import Autoencoder
    from autoencoders.utils import Activations

    import seedstab.sae  # noqa: F401

    torch.backends.opt_einsum.strategy = "auto-hq"             # as the authors set it; the default path needs far more memory
    man = json.loads((args.cache / "manifest.json").read_text())
    it = iter(Activations(path=args.cache, batch_size=32, model_name=man["model_name"], layer=man["layer"], hook=man["hook"]))
    batches = [next(it)[0] for _ in range(args.batches)]
    rows = []
    for path in args.ae:
        row = {"autoencoder": path.name}
        for label, dtype, canon in (("bf16_canonicalized", torch.bfloat16, True), ("bf16", torch.bfloat16, False),
                                    ("float32", torch.float32, False), ("float32_canonicalized", torch.float32, True)):
            ae = Autoencoder.from_path(path).cuda().to(dtype)
            if canon:
                ae.canonicalize()
            vals = []
            with torch.no_grad():
                for b in batches:
                    x = b.cuda().to(dtype)
                    # the body of their loss_fn, without torch.compile (same formula and dtype)
                    recon_sq, cross, target = ae.reconstruction(ae(x), x)
                    vals.append(float(((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean()))
            row[label] = {"first_batch": vals[0], "mean": sum(vals) / len(vals), "batches": vals}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"cache": str(args.cache), "tokens_per_batch": 8192, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
