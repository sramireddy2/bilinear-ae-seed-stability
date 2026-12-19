"""Training-length comparison: three seeds at 2,048 steps next to the first three seeds at
1,024 steps, scored on the same tokens and analysed the same way (infra/gpu_run.sh long).

    python scripts/long_table.py runs        # prints markdown, writes runs/long_summary.json
"""
import json
import pathlib
import statistics as st
import sys


def ms(v):
    return {"mean": st.mean(v), "sd": st.stdev(v) if len(v) > 1 else 0.0, "n": len(v)}


def f(x, d=3):
    return f"{x['mean']:.{d}f} ± {x['sd']:.{d}f}"


def nmse(path):
    r = json.loads(path.read_text())
    m = r.get("metrics", r)
    return (m.get("nmse_product") or m["nmse_product_as_trained"])["mean"]      # bilinear records name it "as trained"


def row(table, theta):
    return next(r for r in table if abs(r["theta"] - theta) < 1e-9)


def main():
    runs = pathlib.Path(sys.argv[1])
    out = {"error": {}, "stability": {}, "duplicates": {}}
    groups = {
        "composite, 1,024 steps": "composite-l18-x16-b8-h3e-1-seed{s}", "composite, 2,048 steps": "composite-l18-x16-b8-h3e-1-steps2048-seed{s}",
        "topk, 1,024 steps": "topk-l18-x8-k32-h0-seed{s}", "topk, 2,048 steps": "topk-l18-x8-k32-h0-steps2048-seed{s}",
    }
    print("| Model | Seeds | Held-out product NMSE | Training-token product NMSE |\n| --- | --- | --- | --- |")
    for label, pat in groups.items():
        e = {}
        for split in ("heldout", "cache_head"):
            v = [nmse(runs / "long" / split / f"{pat.format(s=s)}.json") for s in range(3) if (runs / "long" / split / f"{pat.format(s=s)}.json").exists()]
            if v:
                e[split] = ms(v)
        if e:
            out["error"][label] = e
            print(f"| {label} | {e['heldout']['n']} | {f(e['heldout'], 4)} | {f(e['cache_head'], 4)} |")
    for cand in sorted((runs / "long" / "heldout").glob("*.json")) if (runs / "long" / "heldout").exists() else []:
        if "seed" not in cand.name:
            out["error"][cand.stem] = {"heldout": nmse(cand), "cache_head": nmse(runs / "long" / "cache_head" / cand.name)}
            print(f"| {cand.stem} | 1 | {out['error'][cand.stem]['heldout']:.4f} | {out['error'][cand.stem]['cache_head']:.4f} |")

    print("\n| Study (3 seeds; stable = found in both other seeds) | θ | Stable, any match | Unstable | Stable, near-copies merged | Stable, one-to-one | Latents with a near-copy ≥ 0.9 | Distinct at 0.9 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for name in ("composite_3seeds", "composite_long", "topk_3seeds", "topk_long"):
        p = runs / "seed_study" / f"{name}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())["result"]
        ded = next(d for d in r["stability_dedup"] if abs(d["level"] - 0.9) < 1e-9)
        out["stability"][name] = {}
        for theta in (0.49, 0.7):
            a, d, h = row(r["stability"], theta), row(ded["stability"], theta), row(r["stability_hungarian"], theta)
            out["stability"][name][str(theta)] = {"stable": a["stable"], "unstable": a["unstable"], "stable_dedup_0.9": d["stable"],
                                                  "stable_hungarian": h["stable"], "has_duplicate_0.9": r["redundancy"]["has_duplicate@0.9"],
                                                  "distinct_0.9": ded["distinct"]}
            print(f"| {name} | {theta} | {f(a['stable'])} | {f(a['unstable'])} | {f(d['stable'])} | {f(h['stable'])} | "
                  f"{f(r['redundancy']['has_duplicate@0.9'])} | {f(ded['distinct'])} |")
    for name in ("composite_duplicates", "composite_long_duplicates"):
        p = runs / "seed_study" / f"{name}.json"
        if p.exists():
            out["duplicates"][name] = json.loads(p.read_text())
    (runs / "long_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
