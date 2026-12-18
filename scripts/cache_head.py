"""Copy tokens from a training cache into the evaluation-set format.

    --part head   the first N tokens the trainer sees (the paper's own evaluation protocol:
                  `figures/pareto.py` scores the first training batch)
    --part tail   the last N tokens of the cache, which a default-length run never trains on
                  (used for statistics such as per-latent standard deviations, and validation)
"""
import argparse
import json
import pathlib

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--cache", required=True, type=pathlib.Path)
ap.add_argument("--out", required=True, type=pathlib.Path)
ap.add_argument("--tokens", type=int, default=8192)
ap.add_argument("--part", choices=["head", "tail"], default="head")
args = ap.parse_args()

shards = sorted(args.cache.glob("shard_*.safetensors"))
order = shards if args.part == "head" else shards[::-1]
parts, n = [], 0
for path in order:
    with safe_open(str(path), framework="pt") as f:
        a = f.get_tensor("acts")
    take = a[: args.tokens - n] if args.part == "head" else a[-(args.tokens - n):]
    parts.append(take.float())
    n += len(take)
    if n >= args.tokens:
        break
acts = torch.cat(parts if args.part == "head" else parts[::-1])
args.out.mkdir(parents=True, exist_ok=True)
save_file({"acts": acts}, str(args.out / "eval.safetensors"))
manifest = json.loads((args.cache / "manifest.json").read_text())
(args.out / "manifest.json").write_text(json.dumps(
    {**manifest, "source_cache": str(args.cache), "part": args.part, "total_tokens": len(acts),
     "note": "training-cache tokens, not held out" if args.part == "head" else "cache tail, unused by a default run"},
    indent=2))
print(f"{args.part}: {len(acts)} tokens -> {args.out}")
