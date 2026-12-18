"""Training activation cache from a randomly initialised model (the control), in the authors' format.

For the trained model use the authors' own `extract` command. This script exists because
their extractor always loads pretrained weights; it repeats their stream (same dataset,
shuffle seed, tokenisation, hook, dropped first position and padding) and hands it to their
`write_shards`, so the cache is read by their trainer unchanged.

The model is built from the pretrained model's config with fresh weights
(`AutoModelForCausalLM.from_config`, seeded by --init-seed), as in Gerasimov et al.'s
random-transformer control.

    python scripts/extract_train.py --model Qwen/Qwen3.5-0.8B --out _activations/qwen3.5-0.8b-rand-l18-mlp --steps 1280
"""
import argparse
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

    ds = (load_dataset(args.dataset, name=args.subset, split="train", streaming=True)
          .shuffle(seed=args.seed, buffer_size=10_000)
          .map(lambda b: tok(b["text"], truncation=True, padding="max_length", max_length=args.seq_len), batched=True)
          .select_columns(["input_ids", "attention_mask"])
          .with_format("torch"))

    sequences = []

    def stream():
        offset = 0
        for batch in ds.iter(batch_size=args.batch):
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
            "random_init": not args.pretrained, "init_seed": args.init_seed}
    write_shards(args.out, stream(), meta=meta, steps=args.steps, seed=args.seed, sequences=sequences)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
