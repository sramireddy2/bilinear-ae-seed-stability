"""Mean ± standard deviation over seeds of the set-ablation records (scripts/ablate_sets.py).

    python scripts/ablate_table.py runs/seed_study        # prints markdown, writes ablate_summary.json
"""
import json
import pathlib
import statistics as st
import sys


def ms(v):
    return {"mean": st.mean(v), "sd": st.stdev(v) if len(v) > 1 else 0.0, "n": len(v)}


def main():
    root = pathlib.Path(sys.argv[1])
    out = {}
    studies = sorted({p.name.split("_ablate_seed")[0] for p in root.glob("*_ablate_seed*.json")})
    for kind in studies:                      # one table per study name (composite, topk, composite_long, ...)
        recs = [json.loads(p.read_text()) for p in sorted(root.glob(f"{kind}_ablate_seed*.json"))]
        k = recs[0]["full"]["latents"]
        out[kind] = {"seeds": len(recs), "full": ms([r["full"]["nmse_product"] for r in recs]), "rows": {}}
        for key in recs[0]["table"]:
            out[kind]["rows"][key] = {
                "share_of_latents_kept": ms([r["table"][key]["latents"] / k for r in recs]),
                "nmse_product": ms([r["table"][key]["nmse_product"] for r in recs]),
                "random_same_size": ms([r["table"][key]["random_same_size"]["mean"] for r in recs])}
    (root / "ablate_summary.json").write_text(json.dumps(out, indent=1))
    f = lambda x: f"{x['mean']:.3f} ± {x['sd']:.3f}"
    for kind, d in out.items():
        print(f"\n{kind}: {d['seeds']} seeds, all latents {f(d['full'])}\n")
        print("| threshold / kept or dropped / set | share of latents kept | product NMSE | random sets of the same size |")
        print("| --- | --- | --- | --- |")
        for key, r in d["rows"].items():
            print(f"| {key} | {r['share_of_latents_kept']['mean']:.1%} | {f(r['nmse_product'])} | {f(r['random_same_size'])} |")


if __name__ == "__main__":
    main()
