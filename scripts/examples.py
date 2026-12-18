"""Look at examples: top-activating held-out tokens for randomly chosen stable and unstable latents.

    python scripts/examples.py --study runs/seed_study/composite --ae W/...-seed0 --run 0 \
        --eval data/eval-heldout --theta 0.49 --out runs/examples/composite_0.49.md

Latents are drawn at random (fixed seed) from the stable and the unstable set of run `--run`
at threshold `--theta`, so the examples are not hand-picked. For each latent the script
prints summary statistics and the tokens with the largest activation, each with the text
before it. For bilinear latents "activation" is the deviation from the latent's off value
(z_i + offset_i), and the largest positive and largest negative deviations are both shown.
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


def clean(s: str) -> str:
    return s.replace("\n", "⏎").replace("|", "¦").replace("`", "'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True, type=pathlib.Path, help="seed study path without extension")
    ap.add_argument("--ae", required=True, type=pathlib.Path)
    ap.add_argument("--run", type=int, default=0, help="index of --ae among the study's runs")
    ap.add_argument("--eval", required=True, type=pathlib.Path)
    ap.add_argument("--theta", type=float, required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--context", type=int, default=14)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--tokenizer", default=None, help="defaults to the eval set's model_name")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from autoencoders import Autoencoder

    import seedstab.sae  # noqa: F401
    from seedstab import sparsity as sp

    study = json.loads(args.study.with_suffix(".json").read_text())
    st = load_file(str(args.study.with_suffix(".safetensors")))
    assert pathlib.Path(study["runs"][args.run]).name == args.ae.name, "--ae is not run --run of the study"
    p = st[f"p_hat@{args.theta}/run{args.run}"]
    best = st[f"best_match/run{args.run}"]                           # (other runs, k)
    gen = torch.Generator().manual_seed(args.seed)
    chosen = {}
    for label, ids in (("stable", torch.nonzero(p >= 0.95).flatten()), ("unstable", torch.nonzero(p <= 0.05).flatten())):
        chosen[label] = ids[torch.randperm(len(ids), generator=gen)[: args.n]].sort().values
    ids = torch.cat(list(chosen.values()))

    ev = load_file(str(args.eval / "eval.safetensors"))
    manifest = json.loads((args.eval / "manifest.json").read_text())
    acts = ev["acts"].float()[: args.max_tokens]
    seq_idx, pos = ev["seq_idx"][: len(acts)].long(), ev["pos"][: len(acts)].long()
    seqs = load_file(str(args.eval / "sequences.safetensors"))["sequences"].long()
    tok = None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer or manifest["model_name"])
    except Exception as e:                                              # offline or fabricated data
        print(f"no tokenizer ({type(e).__name__}); showing token ids", flush=True)
    decode = (lambda t: tok.decode(t)) if tok is not None else (lambda t: " ".join(str(int(i)) for i in t))

    ae = Autoencoder.from_path(args.ae).float().to(args.device)
    bilinear = not study["kind"].startswith("topk")
    cols = []
    with torch.no_grad():
        for i in range(0, len(acts), 8192):
            z = ae.encode(acts[i:i + 8192].to(args.device))
            if bilinear:
                z = z + ae.offset
            cols.append(z[:, ids.to(args.device)].cpu())
    a = torch.cat(cols)                                                 # (tokens, chosen latents)

    def context(t: int) -> str:
        s, q = int(seq_idx[t]), int(pos[t])
        before = decode(seqs[s, max(0, q - args.context):q])
        return f"{clean(before)}**[[{clean(decode(seqs[s, q:q + 1]))}]]**{clean(decode(seqs[s, q + 1:q + 3]))}"

    lines = [f"# Example latents: {study['name']}, run {args.run}, threshold {args.theta}", "",
             f"Autoencoder `{args.ae.name}`; {len(acts):,} held-out tokens from `{args.eval.name}`. "
             f"{args.n} latents drawn at random (seed {args.seed}) from each of the stable set "
             f"({int((p >= 0.95).sum())} latents) and the unstable set ({int((p <= 0.05).sum())}). "
             "The token in double brackets is the one the activation was read at.", ""]
    col = 0
    for label, lat in chosen.items():
        lines += [f"## {label.capitalize()} latents", ""]
        for i in lat.tolist():
            v = a[:, col]
            col += 1
            stats = [f"best match in the other runs: {', '.join(f'{c:.2f}' for c in best[:, i].tolist())}"]
            if bilinear:
                stats.append(f"Hoyer density over tokens: {sp.hoyer_density(v.double(), 0).item():.3f}")
                if f"support/run{args.run}" in st:
                    stats.append(f"hidden units used: {int(st[f'support/run{args.run}'][i])}")
                if f"form_effective_rank/run{args.run}" in st:
                    stats.append(f"effective rank of the form: {st[f'form_effective_rank/run{args.run}'][i].item():.1f}")
                stats.append(f"s.d. of deviation: {v.std().item():.3f}")
            else:
                stats.append(f"fires on {(v != 0).float().mean().item():.4%} of tokens")
            lines += [f"### Latent {i}", "", "; ".join(stats), ""]
            groups = [("largest", torch.topk(v, args.top))]
            if bilinear:
                groups = [("largest positive deviation", torch.topk(v, args.top)),
                          ("largest negative deviation", torch.topk(-v, args.top))]
            for name, tk in groups:
                lines += [f"*{name}*", ""]
                for val, t in zip(tk.values.tolist(), tk.indices.tolist()):
                    sign = -1 if name.endswith("negative deviation") else 1
                    lines.append(f"- `{sign * val:+.2f}` {context(t)}")
                lines.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {args.out}: {', '.join(f'{k} {len(v)}' for k, v in chosen.items())}")


if __name__ == "__main__":
    main()
