"""Build a fixed evaluation set of activations, held out from training.

Mirrors the authors' extraction (autoencoders/utils/cache.py, `_live`): same tokenisation
(truncate / pad to `seq_len`), same hook (input of `layers[layer].mlp`), first position and
padding dropped. Differences, all recorded in the manifest:

* the document stream uses a different shuffle seed from training (training uses seed 0);
* any sequence whose token row also appears in a training cache passed with --exclude is
  dropped, so disjointness from our own training data is checked exactly, not assumed;
* tokens are kept in document order (no shuffle buffer), with (seq_idx, pos) provenance.

    python scripts/extract_eval.py --model Qwen/Qwen3.5-0.8B --out DATA/eval-qwen3.5-0.8b-l18 \
        --sequences 512 --seed 1234 [--exclude _activations/qwen3.5-0.8b-l18-mlp]
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

import torch
from safetensors.torch import load_file, save_file

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "manifolds" / "src"))


def row_hashes(seqs: torch.Tensor) -> set[bytes]:
    return {hashlib.sha1(r.numpy().tobytes()).digest() for r in seqs.int()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--hook", default="mlp")
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    ap.add_argument("--subset", default="sample-10BT")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--sequences", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234, help="stream shuffle seed; training uses 0")
    ap.add_argument("--buffer", type=int, default=10_000)
    ap.add_argument("--exclude", type=pathlib.Path, nargs="*", default=[],
                    help="training cache folders whose sequences must not appear here")
    ap.add_argument("--random-init", action="store_true",
                    help="randomly initialised model with the same architecture (control)")
    ap.add_argument("--init-seed", type=int, default=0)
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    assert not (args.out / "manifest.json").exists(), f"{args.out} already holds an evaluation set"
    assert args.seed != 0, "seed 0 is the training stream"

    from datasets import load_dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from autoencoders.utils.hooks import Hooked, hook_module

    dtype = {"auto": torch.bfloat16 if args.device == "cuda" else torch.float32,
             "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if args.random_init:
        torch.manual_seed(args.init_seed)
        cfg = AutoConfig.from_pretrained(args.model)
        cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg   # multimodal wrapper config
        model = AutoModelForCausalLM.from_config(cfg)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model = model.to(args.device, dtype).eval()
    module = hook_module(model, args.layer, args.hook)
    hooked = Hooked(model, module)
    print(f"hooked module: layers[{args.layer}].{args.hook} = {type(module).__name__}; "
          f"layers = {len(model.model.layers)}; dtype = {dtype}", flush=True)

    excluded: set[bytes] = set()
    for path in args.exclude:
        excluded |= row_hashes(load_file(str(path / "sequences.safetensors"))["sequences"])

    ds = (load_dataset(args.dataset, name=args.subset, split="train", streaming=True)
          .shuffle(seed=args.seed, buffer_size=args.buffer)
          .map(lambda b: tok(b["text"], truncation=True, padding="max_length", max_length=args.seq_len),
               batched=True)
          .select_columns(["input_ids", "attention_mask"])
          .with_format("torch"))

    acts, seq_idx, pos, seqs = [], [], [], []
    n_seq, n_dropped, t0 = 0, 0, time.time()
    for batch in ds.iter(batch_size=args.batch):
        ids, attn = batch["input_ids"], batch["attention_mask"]
        keep = torch.tensor([hashlib.sha1(r.int().numpy().tobytes()).digest() not in excluded for r in ids])
        n_dropped += int((~keep).sum())
        ids, attn = ids[keep][: args.sequences - n_seq], attn[keep][: args.sequences - n_seq]
        if len(ids) == 0:
            continue
        with torch.no_grad():
            a = hooked(input_ids=ids.to(args.device), attention_mask=attn.to(args.device))
        mask = attn.bool().clone()
        mask[:, 0] = False                                      # authors drop the first position
        b, t = ids.shape
        acts.append(a[mask.to(a.device)].float().cpu())
        seq_idx.append((torch.arange(b) + n_seq)[:, None].expand(b, t)[mask].int())
        pos.append(torch.arange(t)[None, :].expand(b, t)[mask].int())
        seqs.append(ids.int())
        n_seq += b
        print(f"{n_seq}/{args.sequences} sequences, {time.time() - t0:.0f}s", flush=True)
        if n_seq >= args.sequences:
            break

    acts = torch.cat(acts)
    args.out.mkdir(parents=True, exist_ok=True)
    save_file({"acts": acts, "seq_idx": torch.cat(seq_idx), "pos": torch.cat(pos)},
              str(args.out / "eval.safetensors"))
    save_file({"sequences": torch.cat(seqs)}, str(args.out / "sequences.safetensors"))
    norms = acts.norm(dim=-1)
    manifest = {
        "model_name": args.model, "random_init": args.random_init, "init_seed": args.init_seed,
        "layer": args.layer, "hook": args.hook, "hooked_module": type(module).__name__,
        "dataset_name": args.dataset, "dataset_subset": args.subset, "sequence_length": args.seq_len,
        "stream_seed": args.seed, "buffer_size": args.buffer, "n_sequences": n_seq,
        "total_tokens": int(acts.shape[0]), "d_model": int(acts.shape[1]),
        "model_dtype": str(dtype), "stored_dtype": "float32", "device": args.device,
        "excluded_caches": [str(p) for p in args.exclude], "sequences_dropped_as_training": n_dropped,
        "act_norm_mean": norms.mean().item(), "act_norm_std": norms.std().item(),
        "acts_sha1": hashlib.sha1(acts.numpy().tobytes()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))   # written last
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
