"""Drop from a held-out set every sequence that also appears in a training cache.

The held-out set was built to share no sequence with the first training cache. A larger
cache (for longer training) reads further into the same dataset stream and may contain
held-out sequences. This writes the subset that is still held out, in the same format.

    python scripts/filter_eval.py --eval data/eval-heldout --exclude _activations/<cache> --out data/eval-heldout-long
"""
import argparse
import hashlib
import json
import pathlib

import torch
from safetensors.torch import load_file, save_file


def row_hashes(seqs: torch.Tensor) -> list[bytes]:
    return [hashlib.sha1(r.numpy().tobytes()).digest() for r in seqs.int()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, type=pathlib.Path)
    ap.add_argument("--exclude", required=True, type=pathlib.Path, nargs="+")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--min-tokens", type=int, default=65536, help="fail if fewer tokens than this remain")
    args = ap.parse_args()

    excluded: set[bytes] = set()
    for path in args.exclude:
        excluded |= set(row_hashes(load_file(str(path / "sequences.safetensors"))["sequences"]))
    ev = load_file(str(args.eval / "eval.safetensors"))
    seqs = load_file(str(args.eval / "sequences.safetensors"))["sequences"]
    keep_seq = torch.tensor([h not in excluded for h in row_hashes(seqs)])
    new_index = torch.full((len(seqs),), -1, dtype=torch.int32)
    new_index[keep_seq] = torch.arange(int(keep_seq.sum()), dtype=torch.int32)
    keep_tok = keep_seq[ev["seq_idx"].long()]
    acts = ev["acts"][keep_tok]
    assert len(acts) >= args.min_tokens, f"only {len(acts)} tokens remain held out (need {args.min_tokens})"

    args.out.mkdir(parents=True, exist_ok=True)
    save_file({"acts": acts, "seq_idx": new_index[ev["seq_idx"].long()[keep_tok]], "pos": ev["pos"][keep_tok]},
              str(args.out / "eval.safetensors"))
    save_file({"sequences": seqs[keep_seq]}, str(args.out / "sequences.safetensors"))
    manifest = json.loads((args.eval / "manifest.json").read_text())
    manifest.update({
        "filtered_from": str(args.eval), "also_excluded_caches": [str(p) for p in args.exclude],
        "sequences_before": int(len(seqs)), "sequences_dropped_as_training_here": int((~keep_seq).sum()),
        "n_sequences": int(keep_seq.sum()), "total_tokens": int(acts.shape[0]),
        "acts_sha1": hashlib.sha1(acts.float().numpy().tobytes()).hexdigest(),
    })
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))   # written last
    print(json.dumps({k: manifest[k] for k in ("sequences_before", "sequences_dropped_as_training_here", "n_sequences", "total_tokens")}))


if __name__ == "__main__":
    main()
