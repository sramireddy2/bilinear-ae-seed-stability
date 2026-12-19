"""How much of the reconstruction do the stable and the unstable latents carry?

    python scripts/ablate_sets.py --study runs/seed_study/composite --ae W/...-seed0 --run 0 \
        --eval DATA/eval-heldout --thetas 0.49 0.7 --out runs/seed_study/composite_ablate.json

For run `--run` of a seed study, the latents are split at each threshold into stable
(matched in every other seed), unstable (matched in none) and the rest. The autoencoder is
then evaluated on held-out tokens with only one group kept (all other latents set to zero)
and with one group removed. Every such number is paired with the same evaluation on random
sets of latents of the same size (`--draws` draws), which is the baseline: a group matters
more than its size predicts only if it beats the random sets.

The error is the product-space NMSE used everywhere else in this project; for SAEs the
vector-space NMSE is reported too. "Zero" means the latent is removed from the decoder's
sum; the encoder is unchanged.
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


def groups_at(best, theta):
    ph = (best >= theta).double().mean(0)
    g = {"stable": ph == 1, "unstable": ph == 0}
    g["rest"] = ~(g["stable"] | g["unstable"])
    return g


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True, type=pathlib.Path)
    ap.add_argument("--ae", required=True, type=pathlib.Path)
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--eval", required=True, type=pathlib.Path)
    ap.add_argument("--thetas", type=float, nargs="+", required=True)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from autoencoders import Autoencoder

    import seedstab.sae  # noqa: F401
    from seedstab import sparsity as sp
    from seedstab.forms import Bilinear, bilinear_gram

    rec = json.loads(args.study.with_suffix(".json").read_text())
    want = rec["runs"][args.run].replace("\\", "/").rstrip("/").split("/")[-1]
    assert args.ae.name == want, f"run {args.run} of the study is {want}, not {args.ae.name}"
    best = load_file(str(args.study.with_suffix(".safetensors")))[f"best_match/run{args.run}"]
    ae = Autoencoder.from_path(args.ae).float().to(args.device)
    acts = load_file(str(args.eval / "eval.safetensors"))["acts"].float()[: args.max_tokens]
    sae = rec["kind"].startswith("topk")
    k = best.shape[1]
    K = None
    if not sae:
        w = Bilinear.from_ae(ae, device=args.device)
        K = bilinear_gram(w, w)[0]                       # the decoder as trained

    gen = torch.Generator().manual_seed(args.seed)
    masks = {"full": torch.ones(k, dtype=torch.bool)}
    for theta in args.thetas:
        for name, m in groups_at(best, theta).items():
            n = int(m.sum())
            masks[f"{theta}/keep/{name}"] = m
            masks[f"{theta}/drop/{name}"] = ~m
            for d in range(args.draws):
                r = torch.zeros(k, dtype=torch.bool)
                r[torch.randperm(k, generator=gen)[:n]] = True
                masks[f"{theta}/keep/{name}/random{d}"] = r
                masks[f"{theta}/drop/{name}/random{d}"] = ~r
    names = list(masks)
    M = torch.stack([masks[n] for n in names]).to(args.device)

    prod = {n: [] for n in names}
    vec = {n: [] for n in names}
    for i in range(0, len(acts), args.batch):
        x = acts[i:i + args.batch].to(args.device)
        z = ae.encode(x)
        xs = x.square().sum(-1)
        for j, n in enumerate(names):
            zm = z * M[j]
            if sae:
                xh = ae.decode(zm) if hasattr(ae, "decode") else ae.decoder(zm)
                err = sp.sae_errors(x, xh)
                prod[n].append(err["product"].double().cpu()); vec[n].append(err["vector"].double().cpu())
            else:
                prod[n].append(sp.bilinear_nmse(zm, z, xs, K).double().cpu())

    def mean(d, n):
        return torch.cat(d[n]).mean().item() if d[n] else None

    res = {n: {"latents": int(masks[n].sum()), "nmse_product": mean(prod, n), "nmse_vector": mean(vec, n)} for n in names}
    full = res["full"]["nmse_product"]
    table = {}
    for theta in args.thetas:
        for mode in ("keep", "drop"):
            for g in ("stable", "unstable", "rest"):
                key = f"{theta}/{mode}/{g}"
                rnd = [res[f"{key}/random{d}"]["nmse_product"] for d in range(args.draws)]
                rt = torch.tensor(rnd, dtype=torch.float64)
                table[key] = {"latents": res[key]["latents"], "nmse_product": res[key]["nmse_product"],
                              "random_same_size": {"mean": rt.mean().item(), "sd": rt.std().item() if len(rnd) > 1 else 0.0,
                                                   "values": rnd}}
                if sae:
                    table[key]["nmse_vector"] = res[key]["nmse_vector"]
                    table[key]["random_same_size_vector"] = [res[f"{key}/random{d}"]["nmse_vector"] for d in range(args.draws)]
    out = {"study": rec["name"], "kind": rec["kind"], "autoencoder": str(args.ae), "run": args.run, "tokens": len(acts),
           "eval_set": str(args.eval), "full": res["full"], "table": table, "draws": args.draws, "seed": args.seed}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"=== {rec['name']} run {args.run}: full model product NMSE {full:.4f} on {len(acts)} tokens")
    for key, t in table.items():
        print(f"  {key:22s} {t['latents']:5d} latents  NMSE {t['nmse_product']:.4f}   random sets of that size "
              f"{t['random_same_size']['mean']:.4f} ± {t['random_same_size']['sd']:.4f}")


if __name__ == "__main__":
    main()
