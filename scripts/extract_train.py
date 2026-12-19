"""Training activation cache from a randomly initialised model (the control), in the authors' format.

For the trained model use the authors' own `extract` command. This script exists because
their extractor always loads pretrained weights; it repeats their stream (same dataset,
shuffle seed, tokenisation, hook, dropped first position and padding) and hands it to their
`write_shards`, so the cache is read by their trainer unchanged.

With --from-cache the token sequences are read from an existing cache's
`sequences.safetensors` instead of the dataset stream, so the random model sees exactly the
text the trained model's cache was built from. This is also the only practical route on a
30 GB machine: the dataset stream alone holds about 24 GB of host memory.

The model is built from the pretrained model's config with fresh weights
(`AutoModelForCausalLM.from_config`, seeded by --init-seed), as in Gerasimov et al.'s
random-transformer control.

    python scripts/extract_train.py --model Qwen/Qwen3.5-0.8B --out _activations/qwen3.5-0.8b-rand-l18-mlp \
        --from-cache _activations/qwen3.5-0.8b-l18-mlp
"""
import argparse
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "manifolds" / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--hook", default="mlp")
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--subset", default="sample-10BT")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1280)
    ap.add_argument("--seed", type=int, default=0, help="stream and shard shuffle seed (authors' default 0)")
    ap.add_argument("--init-seed", type=int, default=0)
    ap.add_argument("--pretrained", action="store_true", help="load pretrained weights instead (for testing)")
    ap.add_argument("--from-cache", type=pathlib.Path, default=None,
                    help="take token sequences from this cache instead of the dataset stream")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    assert not (args.out / "manifest.json").exists(), f"cache already exists at {args.out}"

    from datasets import load_dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from autoencoders.utils import write_shards
    from autoencoders.utils.hooks import Hooked, hook_module

    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if args.pretrained:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    else:
        torch.manual_seed(args.init_seed)
        cfg = AutoConfig.from_pretrained(args.model)
        cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg   # multimodal wrapper config
        model = AutoModelForCausalLM.from_config(cfg)
    model = model.to(args.device, dtype).eval()
    hooked = Hooked(model, hook_module(model, args.layer, args.hook))

    if args.from_cache:
        from safetensors.torch import load_file
        src = json.loads((args.from_cache / "manifest.json").read_text())
        assert (src["dataset_name"], src["dataset_subset"], src["sequence_length"]) == (args.dataset, args.subset, args.seq_len)
        all_ids = load_file(str(args.from_cache / "sequences.safetensors"))["sequences"].long()
        args.steps = min(args.steps, len(all_ids) // args.batch)
        pad = tok.pad_token_id

        def batches():
            for i in range(0, args.steps * args.batch, args.batch):
                ids = all_ids[i:i + args.batch]
                yield {"input_ids": ids, "attention_mask": (ids != pad).long()}
    else:
        ds = (load_dataset(args.dataset, name=args.subset, split="train", streaming=True)
              .shuffle(seed=args.seed, buffer_size=10_000)
              .map(lambda b: tok(b["text"], truncation=True, padding="max_length", max_length=args.seq_len), batched=True)
              .select_columns(["input_ids", "attention_mask"])
              .with_format("torch"))

        def batches():
            return ds.iter(batch_size=args.batch)

    sequences = []

    def stream():
        offset = 0
        for batch in batches():
            with torch.no_grad():
                ids = batch["input_ids"].to(args.device)
                attn = batch["attention_mask"].to(args.device)
                acts = hooked(input_ids=ids, attention_mask=attn)
                mask = attn.bool()
                mask[:, 0] = False
                b, t = ids.shape
                seq_idx = (torch.arange(b, device=args.device) + offset)[:, None].expand(b, t)
                pos = torch.arange(t, device=args.device)[None, :].expand(b, t)
                offset += b
            sequences.append(ids.cpu().int())
            yield acts[mask], seq_idx[mask], pos[mask]

    meta = {"model_name": args.model, "layer": args.layer, "hook": args.hook, "dataset_name": args.dataset,
            "dataset_subset": args.subset, "sequence_length": args.seq_len,
            "random_init": not args.pretrained, "init_seed": args.init_seed,
            "sequences_from": str(args.from_cache) if args.from_cache else None}
    write_shards(args.out, stream(), meta=meta, steps=args.steps, seed=args.seed, sequences=sequences)
    man = json.loads((args.out / "manifest.json").read_text())
    if args.from_cache and args.steps == src["total_steps"] and man["total_tokens"] != src["total_tokens"]:
        (args.out / "manifest.json").unlink()                           # a cache without a manifest is not used
        raise SystemExit(f"token count {man['total_tokens']} differs from the source cache's {src['total_tokens']}: "
                         "the padding mask rebuilt from the pad token does not match the tokenizer's")
    print(f"wrote {args.out}: {man['total_tokens']:,} tokens in {args.steps} steps")

if __name__ == "__main__":
    main()
