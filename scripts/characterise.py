"""What distinguishes stable from unstable latents?

    python scripts/characterise.py --study runs/seed_study/topk --evals E0 E1 E2 E3 E4 \
        --thetas 0.49 0.7 --out runs/seed_study/topk_characterise.json

`--evals` are the per-run scoring records (path without extension, written by
eval_recon.py), in the same order as the study's runs. For each run and threshold the
latents are split into stable (matched in every other run), unstable (matched in none) and
the rest, and the median of each per-latent property is reported per group, then averaged
over runs (mean and standard deviation over runs). A Spearman correlation between the
property and the latent's mean best-match cosine is reported too, which needs no threshold.

For SAEs the split is repeated among latents that fire at least once on the held-out set,
because a latent that never fires is trivially "unstable".
"""
import argparse
import json
import pathlib
import sys

import torch
from safetensors.torch import load_file
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def mean_sd(vals):
    t = torch.tensor([v for v in vals if v == v], dtype=torch.float64)
    if len(t) == 0:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    return {"mean": t.mean().item(), "sd": t.std().item() if len(t) > 1 else 0.0, "n": len(t)}


def median(x):
    x = x[~torch.isnan(x)]
    return x.double().median().item() if len(x) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True, type=pathlib.Path)
    ap.add_argument("--evals", required=True, nargs="+", type=pathlib.Path)
    ap.add_argument("--thetas", type=float, nargs="+", default=[0.49, 0.7])
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    rec = json.loads(args.study.with_suffix(".json").read_text())
    arrays = load_file(str(args.study.with_suffix(".safetensors")))
    n = rec["n_runs"]
    assert len(args.evals) == n, f"need {n} scoring records, one per run"
    for a, e in enumerate(args.evals):          # the scoring record must belong to the study's run
        want = rec["runs"][a].replace("\\", "/").rstrip("/").split("/")[-1]
        assert e.name == want, f"run {a} is {want}, scoring record is {e.name}"

    props_per_run = []
    for a, e in enumerate(args.evals):
        ev = load_file(str(e.with_suffix(".safetensors")))
        p = {k: v.double() for k, v in ev.items()}
        for k in ("sq_norm", "form_effective_rank", "support", "within_nn"):
            if f"{k}/run{a}" in arrays:
                p[k] = arrays[f"{k}/run{a}"].double()
        props_per_run.append(p)
    names = sorted(set.intersection(*[set(p) for p in props_per_run]))
    sae = "fire_rate" in names

    out = {"study": rec["name"], "kind": rec["kind"], "n_runs": n, "properties": names, "by_theta": {}, "spearman": {}}
    mean_best = [arrays[f"best_match/run{a}"].double().mean(0) for a in range(n)]
    for k in names:
        rs = []
        for a in range(n):
            x = props_per_run[a][k]
            ok = ~torch.isnan(x)
            rs.append(spearmanr(x[ok].numpy(), mean_best[a][ok].numpy()).statistic)
        out["spearman"][k] = mean_sd(rs)

    for theta in args.thetas:
        res = {"groups": {}, "share": {}}
        acc = {g: {k: [] for k in names} for g in ("stable", "unstable", "rest")}
        share = {g: [] for g in ("stable", "unstable", "rest")}
        alive_share = {g: [] for g in ("stable", "unstable", "rest")}
        dead_in = {g: [] for g in ("stable", "unstable", "rest")}
        for a in range(n):
            ph = (arrays[f"best_match/run{a}"] >= theta).double().mean(0)
            groups = {"stable": ph == 1, "unstable": ph == 0}
            groups["rest"] = ~(groups["stable"] | groups["unstable"])
            alive = props_per_run[a]["fire_rate"] > 0 if sae else torch.ones_like(ph, dtype=torch.bool)
            for g, m in groups.items():
                share[g].append(m.double().mean().item())
                alive_share[g].append((m & alive).sum().item() / alive.sum().item())
                dead_in[g].append((m & ~alive).sum().item() / max(m.sum().item(), 1))
                for k in names:
                    acc[g][k].append(median(props_per_run[a][k][m & alive]))
        for g in acc:
            res["groups"][g] = {k: mean_sd(v) for k, v in acc[g].items()}
            res["share"][g] = {"all": mean_sd(share[g]), "among_alive": mean_sd(alive_share[g]),
                               "dead_within_group": mean_sd(dead_in[g])}
        out["by_theta"][str(theta)] = res

    print(f"=== {rec['name']} ({rec['kind']}, {n} runs); medians{' over latents that fire' if sae else ''}, mean ± sd over runs")
    for theta, res in out["by_theta"].items():
        print(f"  theta {theta}")
        for g in ("stable", "unstable", "rest"):
            s = res["share"][g]
            extra = (f", among latents that fire {s['among_alive']['mean']:.3f}, never-firing share of the group "
                     f"{s['dead_within_group']['mean']:.3f}") if sae else ""
            print(f"    {g:9s} share {s['all']['mean']:.3f}{extra}")
        print(f"    {'property':22s}" + "".join(f"{g:>22s}" for g in ("stable", "unstable", "rest")))
        for k in names:
            print(f"    {k:22s}" + "".join(
                f"{res['groups'][g][k]['mean']:>14.4g} ± {res['groups'][g][k]['sd']:<6.2g}" for g in ("stable", "unstable", "rest")))
    print("  Spearman correlation with mean best-match cosine: " + "; ".join(
        f"{k} {v['mean']:+.3f} ± {v['sd']:.3f}" for k, v in out["spearman"].items()))
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
