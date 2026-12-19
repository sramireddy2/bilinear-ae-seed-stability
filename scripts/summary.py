"""Plain-text summary of the seed-study records: the numbers the write-up quotes.

    python scripts/summary.py runs/seed_study
"""
import json
import pathlib
import sys


def fmt(d):
    return f"{d['mean']:.3f} ± {d['sd']:.3f}"


def row_at(rows, theta):
    return next(r for r in rows if abs(r["theta"] - theta) < 1e-9)


def main():
    root = pathlib.Path(sys.argv[1])
    for path in sorted(root.glob("*.json")):
        rec = json.loads(path.read_text())
        if "result" not in rec:          # not a seed-study record (for example a characterise.py output)
            continue
        res = rec["result"]
        print(f"\n=== {rec['name']}: {rec['kind']}, {rec['n_runs']} runs, tags {rec['tags']}, "
              f"{'|cosine|' if rec['absolute_cosine'] else 'cosine'}{', CENTRED' if rec.get('centered') else ''}, commit {rec['commit'][:7]}")
        print("  theta   stable          unstable        mean p_hat" + "".join(f"   | {n}: stable, unstable" for n in rec["nulls"]))
        for theta in (0.3, 0.4, 0.49, 0.5, 0.6, 0.7, 0.8, 0.9):
            r = row_at(res["stability"], theta)
            line = f"  {theta:<6}  {fmt(r['stable']):<15} {fmt(r['unstable']):<15} {fmt(r['mean_p'])}"
            for null in rec["nulls"].values():
                nr = row_at(null["stability"], theta)
                line += f"   | {nr['stable']['mean']:.3f}, {nr['unstable']['mean']:.3f}"
            print(line)
        if "stability_mutual" in res:
            print("  one-to-one (mutual) matching, stable / unstable: " + "; ".join(
                f"{t}: {row_at(res['stability_mutual'], t)['stable']['mean']:.3f} / {row_at(res['stability_mutual'], t)['unstable']['mean']:.3f}"
                for t in (0.3, 0.49, 0.7, 0.9)))
        if "stability_hungarian" in res:
            print("  optimal one-to-one (Hungarian) matching, stable / unstable: " + "; ".join(
                f"{t}: {row_at(res['stability_hungarian'], t)['stable']['mean']:.3f} / {row_at(res['stability_hungarian'], t)['unstable']['mean']:.3f}"
                for t in (0.3, 0.49, 0.7, 0.9)))
        for dd in res.get("stability_dedup", []):
            print(f"  after merging within-run near-duplicates (cosine >= {dd['level']}): {dd['distinct']['mean']:.3f} of latents are distinct; "
                  "stable / unstable among them: " + "; ".join(
                      f"{t}: {row_at(dd['stability'], t)['stable']['mean']:.3f} / {row_at(dd['stability'], t)['unstable']['mean']:.3f}"
                      for t in (0.3, 0.49, 0.7, 0.9)))
        if "redundancy" in res:
            rd = res["redundancy"]
            print(f"  redundancy: mean cosine between different latents within a run {rd['within_mean']['mean']:.3f}, across runs {rd['cross_mean']['mean']:.3f}; "
                  f"nearest neighbour within own run, quantiles {({k: round(v, 3) for k, v in rd['within_nn_quantiles'].items()})}; "
                  f"share whose cross-run best match beats it {rd['cross_beats_within']['mean']:.3f}")
            if "has_duplicate@0.9" in rd:
                print("  near-duplicates within a run: " + "; ".join(
                    f"cosine >= {lv}: {rd[f'has_duplicate@{lv}']['mean']:.3f} of latents have one, {rd[f'distinct_share@{lv}']['mean']:.3f} distinct after merging"
                    for lv in (0.7, 0.9, 0.95)))
        g = res["global_similarity"]
        keys = [k for k in g[0] if k not in ("a", "s")]
        print("  global similarity over run pairs: " + "; ".join(
            f"{k} {sum(x[k] for x in g) / len(g):.3f} [{min(x[k] for x in g):.3f}, {max(x[k] for x in g):.3f}]" for k in keys))
        print(f"  best-match cosine quantiles (trained): {({k: round(v, 3) for k, v in res['best_match_quantiles'].items()})}")
        for name, null in rec["nulls"].items():
            ng = null["global_similarity"]
            print(f"  null {name}: Sim_F(Eq.5) {sum(x['paper_eq5'] for x in ng) / len(ng):.3f}; "
                  f"best-match quantiles {({k: round(v, 3) for k, v in null['best_match_null_quantiles'].items()})}; "
                  f"trained vs untrained Sim_F {null['trained_vs_untrained']['paper_eq5']:.3f}")
        if "hungarian_vs_max" in res:
            hv = res["hungarian_vs_max"]
            for k in [k for k in hv[0] if k.startswith("iou@")]:
                print(f"  Hungarian vs max matching, {k}: {sum(h[k] for h in hv) / len(hv):.3f}")
        chance = res["random_subspace_ev"]["ambient_dim"]
        for theta, v in res["by_theta"].items():
            sizes = v["set_sizes"]
            print(f"  theta {theta}: stable set sizes {sizes['stable']}, unstable {sizes['unstable']}")
            ev = v["ev"]
            if "ranks" not in ev:
                print(f"    subspace metrics skipped: {ev.get('note')}")
                continue
            print(f"    size-matched sets of {ev['size']}; effective rank: " + ", ".join(
                f"{lab} {fmt(v['effective_rank'][lab])}" for lab in ("stable", "unstable") if lab in v["effective_rank"]))
            ranks = ev["ranks"]
            show = [r for r in ranks if r in (8, 32, 128, 512, 1024, 2048) or r == ev["size"]]
            print("    explained variance at rank      " + "".join(f"{r:>8}" for r in show))
            for lab in ("cross/stable", "cross/unstable", "within/unstable", "random_latents->unstable", "stable->unstable"):
                if lab in ev:
                    print(f"    {lab:<32}" + "".join(f"{ev[lab]['mean'][ranks.index(r)]:>8.3f}" for r in show))
            print(f"    {'chance (random subspace)':<32}" + "".join(f"{min(1.0, r / chance):>8.4f}" for r in show))


if __name__ == "__main__":
    main()
