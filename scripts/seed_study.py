"""Seed study for one model type: stability of individual latents and of their subspaces.

    python scripts/seed_study.py --runs W/composite-...-seed0 W/...-seed1 ... --name composite_a0.3 \
        --out runs/seed_study [--nulls 3] [--spectra]

All runs must share one config (same kind and sizes) and differ only in the training seed.
Writes NAME.json (every number) and NAME.safetensors (per-latent tensors).

Null baseline: `--nulls N` builds N untrained autoencoders with the runs' config (fresh
random init, seeds 1000, 1001, ...) and applies the same pipeline. For the composite model
the trained C keeps 0.1% of its entries, so the untrained null is built both ways: dense C
as initialised ("untrained_dense", as in the paper's Fig. 6) and with the same fraction of
entries kept by the authors' mask rule ("untrained_masked").
"""
import argparse
import json
import pathlib
import subprocess
import sys
import time

import torch
from safetensors.torch import save_file

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "manifolds" / "src"))

THETAS = [round(0.30 + 0.05 * i, 2) for i in range(13)] + [0.49]          # 0.30 .. 0.90, and 0.7^2


def git_commit(path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def all_grams(models, kind: str, device, dtype) -> dict:
    """Raw Gram for every ordered pair of runs (CPU tensors)."""
    from seedstab.forms import Bilinear, bilinear_gram, sae_gram, sym_gram
    n, grams = len(models), {}
    if kind.startswith("topk"):
        dec = [m.decoder.weight.detach().to(device=device, dtype=dtype) for m in models]
        for a in range(n):
            for s in range(a, n):
                grams[(a, s)] = sae_gram(dec[a], dec[s]).cpu()
    else:
        ws = [Bilinear.from_ae(m, dtype=dtype, device=device) for m in models]
        for a in range(n):
            for s in range(a, n):
                grams[(a, s)] = sym_gram(*bilinear_gram(ws[a], ws[s])).cpu()
    for a in range(n):
        for s in range(a):
            grams[(a, s)] = grams[(s, a)].T
    return grams


def untrained(config: dict, seed: int, masked: bool):
    from autoencoders import Autoencoder
    torch.manual_seed(seed)
    ae = Autoencoder.from_config(**config).float()
    if masked and hasattr(ae, "down"):
        with torch.no_grad():
            keep = round(ae.down.weight.numel() * masked)
            ae.down.weight.mul_(ae._gauge_mask(ae.down.weight, keep))
    return ae


def analyse(grams, n, absolute, *, ranks, primary_thetas, subsamples, hungarian, sim_h_topk, hungarian_all=False):
    from seedstab import study
    best = study.best_matches(grams, n, absolute)
    out = {"stability": study.stability_table(best, sorted(THETAS)),
           "stability_mutual": study.stability_table(study.best_matches_mutual(grams, n, absolute), sorted(THETAS)),
           "redundancy": study.redundancy(grams, n, absolute),
           "global_similarity": study.global_similarity(grams, n, sim_h_topk=sim_h_topk),
           "best_match_quantiles": study.null_calibration(best, quantiles=(0.05, 0.25, 0.5, 0.75, 0.95))}
    out["stability_dedup"] = [study.dedup_stability(grams, n, absolute, lv, sorted(THETAS)) for lv in (0.9, 0.8)]
    if hungarian:
        out["hungarian_vs_max"] = study.hungarian_check(grams, n, absolute, primary_thetas)
    if hungarian_all:
        out["stability_hungarian"] = study.stability_table(study.best_matches_hungarian(grams, n, absolute), sorted(THETAS))
    out["by_theta"] = {}
    for theta in primary_thetas:
        sets = study.sets_at(best, theta)
        out["by_theta"][str(theta)] = {
            "set_sizes": {lab: [len(sets[a][lab]) for a in range(n)] for lab in ("stable", "unstable")},
            "ev": study.ev_curves(grams, sets, n, ranks, subsamples=subsamples),
            "effective_rank": study.set_effective_ranks(grams, sets, n, subsamples=subsamples),
        }
    return out, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, type=pathlib.Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "seed_study")
    ap.add_argument("--nulls", type=int, default=0)
    ap.add_argument("--thetas", type=float, nargs="*", default=None,
                    help="thresholds at which sets and subspace metrics are computed")
    ap.add_argument("--subsamples", type=int, default=5,
                    help="random size-matched subsamples per ordered run pair (20 pairs for 5 runs)")
    ap.add_argument("--no-hungarian", action="store_true")
    ap.add_argument("--hungarian-all", action="store_true",
                    help="stability table under optimal one-to-one matching for every pair of runs (slow)")
    ap.add_argument("--spectra", action="store_true", help="per-latent eigenvalue effective rank (bilinear)")
    ap.add_argument("--center", action="store_true",
                    help="unit-normalise the latents and subtract each run's mean latent before everything else")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from autoencoders import Autoencoder

    import seedstab.sae  # noqa: F401  (registers kind "topk-std")
    from seedstab import study
    from seedstab import subspace as ss
    from seedstab.forms import Bilinear, forms_chunk

    study.DEVICE = args.device

    t0 = time.time()
    configs = [json.loads((p / "config.json").read_text()) for p in args.runs]
    strip = lambda c: {k: v for k, v in c.items() if k != "tags"}
    assert all(strip(c) == strip(configs[0]) for c in configs), "runs differ in more than their tags"
    config, kind = configs[0], configs[0]["kind"]
    absolute = not kind.startswith("topk")
    d = config["d_model"]
    ambient = d if kind.startswith("topk") else d * (d + 1) // 2
    primary = args.thetas or ([0.7] if kind.startswith("topk") else [0.49, 0.7])
    ranks = sorted({r for r in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1024, 2048, 4096, 8192)})
    models = [Autoencoder.from_path(p).float() for p in args.runs]
    n = len(models)
    dtype = torch.float32

    grams = all_grams(models, kind, args.device, dtype)
    if args.center:
        grams = study.center_grams(grams, n)
    print(f"grams for {n} runs: {time.time() - t0:.0f}s", flush=True)
    result, best = analyse(grams, n, absolute, ranks=ranks, primary_thetas=primary,
                           subsamples=args.subsamples, hungarian=not args.no_hungarian,
                           sim_h_topk=1024, hungarian_all=args.hungarian_all)
    tensors = {f"best_match/run{a}": b.float() for a, b in best.items()}
    for theta in primary:
        for a, sset in study.sets_at(best, theta).items():
            tensors[f"p_hat@{theta}/run{a}"] = sset["p_hat"].float()
    for a in range(n):
        tensors[f"sq_norm/run{a}"] = grams[(a, a)].diag().float()
        cw = study.cos_matrix(grams, a, a, absolute).clone()
        cw.fill_diagonal_(-1.0)
        tensors[f"within_nn/run{a}"] = cw.max(1).values.float().cpu()     # nearest neighbour in its own run
        del cw
    if not kind.startswith("topk"):
        for a, m in enumerate(models):
            if hasattr(m, "down"):
                tensors[f"support/run{a}"] = (m.down.weight != 0).sum(1).float()
        if args.spectra:
            for a, m in enumerate(models):
                w = Bilinear.from_ae(m, dtype=dtype, device=args.device)
                er = []
                for lo in range(0, w.k, 128):
                    ids = torch.arange(lo, min(lo + 128, w.k), device=args.device)
                    er.append(ss.form_effective_rank(torch.linalg.eigvalsh(forms_chunk(w, ids).double())).cpu())
                tensors[f"form_effective_rank/run{a}"] = torch.cat(er).float()
                print(f"spectra run {a}: {time.time() - t0:.0f}s", flush=True)
    result["random_subspace_ev"] = {"ambient_dim": ambient,
                                    "by_rank": {str(r): ss.random_subspace_ev(r, ambient) for r in ranks}}
    del grams

    nulls = {}
    if args.nulls:
        variants = {"untrained": False}
        if kind == "composite":
            frac = float((models[0].down.weight != 0).float().mean())
            variants = {"untrained_dense": False, "untrained_masked": frac}
        base_cfg = {k: v for k, v in config.items()}
        for label, masked in variants.items():
            nm = [untrained(base_cfg, 1000 + i, masked) for i in range(args.nulls)]
            g = all_grams(nm, kind, args.device, dtype)
            if args.center:
                g = study.center_grams(g, args.nulls)
            res, nbest = analyse(g, args.nulls, absolute, ranks=ranks, primary_thetas=primary,
                                 subsamples=args.subsamples, hungarian=False, sim_h_topk=1024)
            res["best_match_null_quantiles"] = study.null_calibration(nbest)
            nulls[label] = res
            for a, b in nbest.items():
                tensors[f"null/{label}/best_match/run{a}"] = b.float()
            # trained run 0 against an untrained run: the paper's "random" row
            g2 = all_grams([models[0], nm[0]], kind, args.device, dtype)
            if args.center:
                g2 = study.center_grams(g2, 2)
            res["trained_vs_untrained"] = study.global_similarity(g2, 2, sim_h_topk=1024)[0]
            print(f"null {label}: {time.time() - t0:.0f}s", flush=True)
            del g, g2

    record = {"name": args.name, "kind": kind, "config": config, "runs": [str(p) for p in args.runs],
              "tags": [c.get("tags") for c in configs], "n_runs": n, "absolute_cosine": absolute,
              "centered": args.center,
              "primary_thetas": primary, "eps": 0.05, "commit": git_commit(ROOT),
              "authors_commit": git_commit(ROOT / "third_party" / "manifolds"),
              "seconds": round(time.time() - t0, 1), "result": result, "nulls": nulls}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(json.dumps(record, indent=2))
    save_file(tensors, str(args.out / f"{args.name}.safetensors"))
    print(json.dumps({"stability": [r for r in result["stability"] if r["theta"] in primary],
                      "global": result["global_similarity"][:3]}, indent=2))


if __name__ == "__main__":
    main()
