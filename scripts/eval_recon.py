"""Score one autoencoder on a fixed evaluation set and write a JSON record.

    python scripts/eval_recon.py --ae PATH/composite-l18-x16-b8-h3e-1 --eval DATA/eval-... --out runs/eval/NAME.json

The record holds the code commit, the evaluation set's manifest and checksum, the
autoencoder's config, and every metric from `seedstab.evaluate`. For bilinear models a
random subset of tokens is also scored with the authors' own `reconstruction` method as a
cross-check of our Gram-based error.
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time

import torch
from safetensors.torch import load_file, save_file

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "manifolds" / "src"))


def git_commit(path: pathlib.Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae", required=True, type=pathlib.Path)
    ap.add_argument("--eval", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--crosscheck-tokens", type=int, default=64)
    ap.add_argument("--save-tensors", action="store_true")
    args = ap.parse_args()

    from autoencoders import Autoencoder

    import seedstab.sae  # noqa: F401  (registers kind "topk-std")
    from seedstab import evaluate as ev

    manifest = json.loads((args.eval / "manifest.json").read_text())
    acts = load_file(str(args.eval / "eval.safetensors"))["acts"].float()
    if args.max_tokens:
        acts = acts[: args.max_tokens]
    ae = Autoencoder.from_path(args.ae).float()
    config = json.loads((args.ae / "config.json").read_text())
    t0 = time.time()
    torch.backends.opt_einsum.strategy = "auto-hq"              # as the authors set it
    if config["kind"].startswith("topk"):
        summary, tensors = ev.eval_topk(ae, acts, batch=args.batch, device=args.device)
    else:
        summary, tensors = ev.eval_bilinear(ae, acts, batch=args.batch, device=args.device)
        if args.crosscheck_tokens:
            g = torch.Generator().manual_seed(0)
            x = acts[torch.randperm(len(acts), generator=g)[: args.crosscheck_tokens]].to(args.device)
            with torch.no_grad():
                z = ae.encode(x)
                recon_sq, cross, target = ae.reconstruction(z, x)
                theirs = ((recon_sq - 2 * cross + target) / target.clamp_min(1e-6)).mean().item()
                from seedstab import sparsity as sp
                from seedstab.forms import Bilinear, bilinear_gram
                w = Bilinear.from_ae(ae, device=args.device)
                ours = sp.bilinear_nmse(z, z, x.square().sum(-1), bilinear_gram(w, w)[0]).mean().item()
            summary["crosscheck"] = {"tokens": len(x), "authors_reconstruction": theirs, "ours": ours,
                                     "abs_diff": abs(theirs - ours)}
    record = {
        "autoencoder": str(args.ae), "config": config, "eval_set": str(args.eval),
        "eval_manifest": manifest, "tokens_used": len(acts), "device": args.device,
        "commit": git_commit(ROOT), "authors_commit": git_commit(ROOT / "third_party" / "manifolds"),
        "torch": torch.__version__, "seconds": round(time.time() - t0, 1), "metrics": summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2))
    if args.save_tensors:
        save_file(tensors, str(args.out.with_suffix(".safetensors")))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
