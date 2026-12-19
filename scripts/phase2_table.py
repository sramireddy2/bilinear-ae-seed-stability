"""Phase 2 numbers as mean ± standard deviation over seeds, from the scoring records.

    python scripts/phase2_table.py runs            # prints markdown, writes runs/phase2_summary.json

Collects held-out scoring records from runs/phase0, phase1, phase2 and phase2b, drops
repeats, random-model and training-length runs, and groups the rest by setting (model type,
optimiser, learning rate, k or Hoyer weight). Also groups the post-hoc L0 curves of the
bilinear models by Hoyer weight.
"""
import json
import pathlib
import statistics as st
import sys

SKIP_TAGS = ("rep", "rand")


def seed_of(tags):
    s = [t for t in tags if t.startswith("seed")]
    return int(s[0][4:]) if s else None


def collect(runs: pathlib.Path):
    """{setting key: {seed: record}} for held-out scoring records."""
    groups = {}
    for phase in ("phase0", "phase1", "phase2", "phase2b"):
        for path in sorted((runs / phase / "heldout").glob("*.json")):
            rec = json.loads(path.read_text())
            cfg, tags = rec["config"], rec["config"].get("tags", [])
            if cfg["kind"] not in ("composite", "topk", "topk-std"):
                continue
            if any(t in SKIP_TAGS or t.startswith("steps") for t in tags) or seed_of(tags) is None:
                continue
            lr = next((t for t in tags if t.startswith("lr")), None)
            opt = "adam" if "adam" in tags else "muon"
            key = (cfg["kind"], opt, lr, cfg.get("k"), cfg["hoyer"] if cfg["kind"] == "composite" else None)
            groups.setdefault(key, {})[seed_of(tags)] = rec
    return groups


def ms(vals):
    return {"mean": st.mean(vals), "sd": st.stdev(vals) if len(vals) > 1 else 0.0, "n": len(vals)}


def summarise(groups):
    rows = []
    for key, by_seed in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        kind, opt, lr, k, hoyer = key
        m = [by_seed[s]["metrics"] for s in sorted(by_seed)]
        prod = [(x["nmse_product"] if kind != "composite" else x["nmse_product_as_trained"])["mean"] for x in m]
        row = {"kind": kind, "optimiser": opt, "lr": lr, "k": k, "hoyer_weight": hoyer, "seeds": sorted(by_seed),
               "nmse_product": ms(prod),
               "hoyer_per_latent": ms([x["hoyer_latent_batch"]["alive_only"] for x in m]),
               "hoyer_per_token": ms([x["hoyer_token"]["mean"] for x in m])}
        if kind != "composite":
            row["nmse_vector"] = ms([x["nmse_vector"]["mean"] for x in m])
            row["never_fired"] = ms([x["never_fired"] for x in m])
        rows.append(row)
    return rows


def posthoc(runs: pathlib.Path):
    """{hoyer weight: {seed: record}} for post-hoc curves."""
    out = {}
    for phase in ("phase2", "phase2b"):
        for path in sorted((runs / phase / "posthoc").glob("*.json")):
            rec = json.loads(path.read_text())
            out.setdefault(rec["config"]["hoyer"], {})[seed_of(rec["config"].get("tags", []))] = rec
    return out


def posthoc_rows(post, decoder="as_trained", off_mode="offset", mode="topk"):
    rows = []
    for hoyer, by_seed in sorted(post.items()):
        values = sorted({r["value"] for rec in by_seed.values() for r in rec["rows"]
                         if r["decoder"] == decoder and r["off_mode"] == off_mode and r["mode"] == mode})
        for v in values:
            sel = [r for rec in by_seed.values() for r in rec["rows"]
                   if r["decoder"] == decoder and r["off_mode"] == off_mode and r["mode"] == mode and r["value"] == v]
            rows.append({"hoyer_weight": hoyer, "mode": mode, "value": v, "seeds": sorted(by_seed),
                         "l0": ms([r["l0"]["mean"] for r in sel]), "nmse_product": ms([r["nmse_product"]["mean"] for r in sel])})
    return rows


def f(x, d=4):
    return f"{x['mean']:.{d}f} ± {x['sd']:.{d}f}"


def main():
    runs = pathlib.Path(sys.argv[1])
    rows = summarise(collect(runs))
    post = posthoc(runs)
    prow = posthoc_rows(post) + posthoc_rows(post, mode="tau")
    (runs / "phase2_summary.json").write_text(json.dumps({"models": rows, "posthoc": prow}, indent=1))
    print("| Model | Setting | Seeds | Product NMSE | Vector NMSE | Hoyer per latent | Never fire |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    names = {("composite", "muon"): "Bilinear composite", ("topk", "muon"): "TopK, authors' (Muon)",
             ("topk", "adam"): "TopK, authors' architecture, Adam", ("topk-std", "adam"): "TopK, standard, Adam"}
    for r in rows:
        setting = f"Hoyer weight {r['hoyer_weight']}" if r["kind"] == "composite" else f"k={r['k']}" + (f", {r['lr']}" if r["lr"] else "")
        vec = f(r["nmse_vector"]) if "nmse_vector" in r else ""
        dead = f"{r['never_fired']['mean']:.0f}" if "never_fired" in r else "0"
        print(f"| {names[(r['kind'], r['optimiser'])]} | {setting} | {len(r['seeds'])} | {f(r['nmse_product'])} | {vec} | "
              f"{f(r['hoyer_per_latent'], 3)} | {dead} |")
    print()
    ks = [32, 64, 128, 512, 2048]
    print("| Bilinear, Hoyer weight | Seeds | " + " | ".join(f"top-{k} per token" for k in ks) + " | all latents |")
    print("| --- | --- | " + " | ".join("---" for _ in ks) + " | --- |")
    for hoyer in sorted(post):
        sel = {r["value"]: r for r in prow if r["hoyer_weight"] == hoyer and r["mode"] == "topk"}
        full = next(r for r in prow if r["hoyer_weight"] == hoyer and r["mode"] == "tau" and r["value"] == 0.0)
        print(f"| {hoyer} | {len(full['seeds'])} | " + " | ".join(f(sel[k]["nmse_product"], 3) for k in ks) + f" | {f(full['nmse_product'], 3)} |")


if __name__ == "__main__":
    main()
