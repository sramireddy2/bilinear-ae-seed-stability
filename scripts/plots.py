"""Figures from the JSON records under runs/. Static PNGs, one message per figure.

    python scripts/plots.py runs figures

Colour follows the model type everywhere: blue = bilinear composite, orange = TopK SAE,
grey = null baselines. Line style carries the second variable, and every series is also
labelled directly or in a legend, so identity never rests on colour alone.
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, GREY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"
COLOR = {"composite": BLUE, "topk": ORANGE, "topk-std": AQUA}
LABEL = {"composite": "Bilinear (composite)", "topk": "TopK SAE", "topk-std": "TopK SAE (standard)"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def load(path):
    return json.loads(pathlib.Path(path).read_text())


def stability_figure(runs: pathlib.Path, out: pathlib.Path):
    """Stable fraction against the match threshold under two counting rules, with controls.

    Left: any match counts (many-to-one), the definition of Gerasimov et al.
    Right: latents of one seed that are near-duplicates of each other (cosine >= 0.9) are
    merged into one before counting.
    Controls: autoencoders trained on a randomly initialised Qwen, and untrained autoencoders.
    """
    sd = runs / "seed_study"
    studies = {k: load(sd / f"{k}.json") for k in ("composite", "topk") if (sd / f"{k}.json").exists()}
    if not studies:
        return
    rand = {k: load(sd / f"{k}_rand.json") for k in studies if (sd / f"{k}_rand.json").exists()}

    def dedup(rec):
        dd = [d for d in rec["result"].get("stability_dedup", []) if abs(d["level"] - 0.9) < 1e-9]
        return dd[0]["stability"] if dd else None

    panels = [("Any match counts (many-to-one)", lambda rec: rec["result"]["stability"])]
    if all(dedup(r) for r in studies.values()):
        panels.append(("Near-duplicates within a seed merged first", dedup))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.9 * len(panels), 3.9), sharey=True, squeeze=False)
    handles = {}
    for ax, (title, get) in zip(axes[0], panels):
        for kind, rec in studies.items():
            rows = sorted(get(rec), key=lambda r: r["theta"])
            x = [r["theta"] for r in rows]
            y = [r["stable"]["mean"] for r in rows]
            e = [r["stable"]["sd"] for r in rows]
            handles[f"{LABEL[kind]}, {rec['n_runs']} seeds"] = ax.plot(x, y, color=COLOR[kind], lw=2)[0]
            ax.fill_between(x, [u - v for u, v in zip(y, e)], [u + v for u, v in zip(y, e)], color=COLOR[kind], alpha=0.15, lw=0)
            # The random-weights control is drawn in the first panel only: it has two seeds and,
            # for the bilinear model, about 60 distinct latents, so its merged curve is not comparable.
            if get is not dedup and kind in rand and get(rand[kind]):
                rr = sorted(get(rand[kind]), key=lambda r: r["theta"])
                handles[f"{LABEL[kind]}, random-weights Qwen"] = ax.plot(
                    [r["theta"] for r in rr], [r["stable"]["mean"] for r in rr], color=COLOR[kind], ls="--", lw=1.4)[0]
            if get is not dedup:
                for null in rec.get("nulls", {}).values():
                    nrows = sorted(null["stability"], key=lambda r: r["theta"])
                    handles["Untrained autoencoders (both types)"] = ax.plot(
                        [r["theta"] for r in nrows], [r["stable"]["mean"] for r in nrows], color=GREY, ls=":", lw=1.4)[0]
        ax.set_title(title)
        ax.set_xlabel("match threshold on cosine (|cosine| for bilinear forms)")
        ax.set_ylim(-0.02, 1.02)
        for v, ls in ((0.7, "-"), (0.49, "--")):
            ax.axvline(v, color=MUTED, lw=0.6, ls=ls, alpha=0.6)
    axes[0][0].set_ylabel("fraction of latents found in every other seed")
    fig.legend(list(handles.values()), list(handles.keys()), loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.12))
    fig.savefig(out / "stability_vs_threshold.png")
    plt.close(fig)


def ev_figure(runs: pathlib.Path, out: pathlib.Path):
    """Cross-seed explained variance of the stable and unstable sets, with controls."""
    for kind in ("composite", "topk"):
        path = runs / "seed_study" / f"{kind}.json"
        if not path.exists():
            continue
        rec = load(path)
        thetas = [t for t, v in rec["result"]["by_theta"].items() if "ranks" in v["ev"]]
        if not thetas:
            continue
        fig, axes = plt.subplots(1, len(thetas), figsize=(4.8 * len(thetas), 3.8), sharey=True, squeeze=False)
        chance = rec["result"]["random_subspace_ev"]["ambient_dim"]
        for ax, theta in zip(axes[0], thetas):
            ev = rec["result"]["by_theta"][theta]["ev"]
            r = ev["ranks"]
            series = [("within/unstable", COLOR[kind], ":", "unstable set, same seed"),
                      ("cross/unstable", COLOR[kind], "-", "unstable set, another seed's subspace"),
                      ("random_latents->unstable", GREY, "-", "control: random latents of the other seed"),
                      ("cross/stable", INK, "--", "stable set, another seed's subspace")]
            for key, color, ls, label in series:
                if key in ev:
                    ax.plot(r, ev[key]["mean"], color=color, ls=ls, label=label, lw=1.8)
            ax.plot(r, [min(1.0, x / chance) for x in r], color=GREY, ls=":", lw=1.2, label="chance: random subspace")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("rank r of the other seed's subspace")
            ax.set_title(f"match threshold {theta}, sets of {ev['size']:,} latents")
        axes[0][0].set_ylabel("explained variance")
        axes[0][0].legend(fontsize=8, loc="upper left")
        fig.suptitle(f"{LABEL[kind]}: is the span of one seed's latents found in another seed?", fontsize=11, y=1.02)
        fig.savefig(out / f"subspace_ev_{kind}.png")
        plt.close(fig)


def similarity_figure(runs: pathlib.Path, out: pathlib.Path):
    """Global similarity (paper Eq. 5) between seeds, next to its reference points."""
    rows = []
    for kind in ("composite", "topk"):
        for name, label in ((kind, "different seeds"), (f"{kind}_same_seed", "same seed, run twice"),
                            (f"{kind}_rand", "random-weights Qwen")):
            path = runs / "seed_study" / f"{name}.json"
            if path.exists():
                vals = [g["paper_eq5"] for g in load(path)["result"]["global_similarity"]]
                rows.append((kind, label, sum(vals) / len(vals), min(vals), max(vals)))
        path = runs / "seed_study" / f"{kind}.json"
        if path.exists():
            for name, null in load(path).get("nulls", {}).items():
                vals = [g["paper_eq5"] for g in null["global_similarity"]]
                rows.append((kind, name.replace("_", " "), sum(vals) / len(vals), min(vals), max(vals)))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(rows) + 1.2))
    for i, (kind, label, mean, lo, hi) in enumerate(rows[::-1]):
        ax.barh(i, mean, color=COLOR[kind], height=0.6)
        ax.plot([lo, hi], [i, i], color=INK, lw=1.2)
        ax.text(max(hi, mean) + 0.01, i, f"{mean:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{LABEL[k]}: {lab}" for k, lab, *_ in rows[::-1]], fontsize=9)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("global similarity Sim_F (paper Eq. 5); line = range over pairs")
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "global_similarity.png")
    plt.close(fig)


def pareto_figures(runs: pathlib.Path, out: pathlib.Path):
    """Error against Hoyer density (both axes), and error against L0."""
    recs = [load(p) for p in sorted((runs / "phase2" / "heldout").glob("*.json"))] if (runs / "phase2").exists() else []
    recs += [load(p) for p in sorted((runs / "phase0" / "heldout").glob("*seed0.json"))] if (runs / "phase0" / "heldout").exists() else []
    recs = [r for r in recs if r["metrics"]["kind"] in ("composite", "topk", "topk-std")]
    if not recs:
        return
    # The standard SAE was trained at four learning rates for k = 32; the one chosen on the
    # validation split is the one the other k use. Only that one is drawn.
    lr_tag = lambda r: next((t for t in r["config"].get("tags", []) if t.startswith("lr")), None)
    chosen = {lr_tag(r) for r in recs if r["metrics"]["kind"] == "topk-std" and r["config"]["k"] != 32}
    if len(chosen) == 1:
        recs = [r for r in recs if r["metrics"]["kind"] != "topk-std" or lr_tag(r) in chosen]

    def err(m):
        return (m["nmse_product"] if m["kind"].startswith("topk") else m["nmse_product_as_trained"])["mean"]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, key, title in ((axes[0], "latent", "Per latent, across tokens"), (axes[1], "token", "Per token, across latents")):
        for kind in ("composite", "topk", "topk-std"):
            pts = []
            for r in recs:
                m, tags = r["metrics"], r["config"].get("tags", [])
                if m["kind"] != kind or (kind == "topk" and "adam" in tags):
                    continue
                x = m["hoyer_latent_batch"]["dead_as_zero"] if key == "latent" else m["hoyer_token"]["mean"]
                lab = f"k={r['config']['k']}" if kind.startswith("topk") else f"α={r['config']['hoyer']}"
                pts.append((x, err(m), lab))
            pts.sort()
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=COLOR[kind], label=LABEL[kind], ms=5)
                if kind == "topk-std":
                    continue                                  # same k as the other SAE series, labelled there
                for i, (x, y, lab) in enumerate(pts):
                    off = (7, -3) if kind == "topk" else (0, 7 if i % 2 == 0 else -13)
                    ax.annotate(lab, (x, y), textcoords="offset points", xytext=off, fontsize=7, color=MUTED,
                                ha="left" if kind == "topk" else "center")
        ax.set_title(title)
        ax.set_xlabel("Hoyer density (0 = one-hot, 1 = uniform)")
    axes[0].set_ylabel("product-space NMSE (held-out tokens)")
    axes[1].legend(fontsize=8)
    fig.savefig(out / "error_vs_hoyer.png")
    plt.close(fig)

    post = sorted((runs / "phase2" / "posthoc").glob("*.json")) if (runs / "phase2" / "posthoc").exists() else []
    if not post:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for path in post:
        rec = load(path)
        alpha = rec["config"]["hoyer"]
        main = alpha == 0.3
        for mode, ls in (("topk", "-"), ("tau", "--")):
            rows = [r for r in rec["rows"] if r["decoder"] == "as_trained" and r["off_mode"] == "offset" and r["mode"] == mode]
            rows = sorted(rows, key=lambda r: r["l0"]["mean"])
            rows = [r for r in rows if r["l0"]["mean"] >= 1]
            if main or mode == "topk":
                ax.plot([r["l0"]["mean"] for r in rows], [r["nmse_product"]["mean"] for r in rows], ls=ls, color=BLUE,
                        alpha=1.0 if main else 0.35, lw=2 if main else 1.2,
                        label=(f"Bilinear α=0.3, {'per-token top-k' if mode == 'topk' else 'threshold in s.d.'}" if main else None))
    for kind in ("topk", "topk-std"):
        pts = sorted((r["metrics"]["l0"]["mean"], err(r["metrics"])) for r in recs
                     if r["metrics"]["kind"] == kind and not (kind == "topk" and "adam" in r["config"].get("tags", [])))
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=COLOR[kind], label=LABEL[kind], ms=5)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("L0: latents switched on per token")
    ax.set_ylabel("product-space NMSE (held-out tokens)")
    ax.set_title("Error at matched L0 (faint blue: other α)")
    ax.legend(fontsize=8)
    fig.savefig(out / "error_vs_l0.png")
    plt.close(fig)


def ablation_figure(runs: pathlib.Path, out: pathlib.Path, theta: str = "0.7"):
    """Error when only the stable or only the unstable latents are kept, against random sets
    of the same size. One panel per model type; markers are individual seeds."""
    sd = runs / "seed_study"
    data = {k: [load(q) for q in sorted(sd.glob(f"{k}_ablate_seed*.json"))] for k in ("composite", "topk")}
    data = {k: v for k, v in data.items() if v}
    if not data:
        return
    fig, axes = plt.subplots(1, len(data), figsize=(4.6 * len(data), 3.9), sharey=True, squeeze=False)
    for ax, (kind, recs) in zip(axes[0], data.items()):
        k_total = recs[0]["full"]["latents"]
        full = sum(r["full"]["nmse_product"] for r in recs) / len(recs)
        for i, g in enumerate(("stable", "unstable")):
            key = f"{theta}/keep/{g}"
            ys = [r["table"][key]["nmse_product"] for r in recs]
            rs = [r["table"][key]["random_same_size"]["mean"] for r in recs]
            share = sum(r["table"][key]["latents"] for r in recs) / len(recs) / k_total
            ax.bar(i - 0.2, sum(ys) / len(ys), width=0.36, color=COLOR[kind], label=f"only the {g} set kept" if False else None)
            ax.bar(i + 0.2, sum(rs) / len(rs), width=0.36, color="#c9c9c9")
            ax.plot([i - 0.2] * len(ys), ys, "o", color=INK, ms=3.5, zorder=3)
            ax.plot([i + 0.2] * len(rs), rs, "o", color=INK, ms=3.5, zorder=3)
            ax.text(i - 0.2, sum(ys) / len(ys) + 0.015, f"{sum(ys) / len(ys):.2f}", ha="center", fontsize=8)
            ax.text(i + 0.2, sum(rs) / len(rs) + 0.015, f"{sum(rs) / len(rs):.2f}", ha="center", fontsize=8)
            ax.text(i, -0.05, f"{g} set only\n({share:.0%} of latents)", ha="center", va="top", fontsize=9,
                    transform=ax.get_xaxis_transform())
        ax.axhline(full, color=INK, lw=1, ls="--")
        ax.text(1.62, full + 0.012, f"all latents: {full:.2f}", ha="right", fontsize=8)
        ax.axhline(1.0, color=MUTED, lw=0.6)
        ax.set_xticks([])
        ax.set_xlim(-0.6, 1.65)
        ax.set_ylim(0, 1.08)
        ax.set_title(LABEL[kind])
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("product-space NMSE (1 = nothing reconstructed)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
               plt.Rectangle((0, 0), 1, 1, color="#c9c9c9")]
    fig.legend(handles[:len(data)] + handles[2:], [f"{LABEL[k]}: the named set" for k in data] + ["random set of the same size"],
               loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.17))
    fig.suptitle(f"Error with only one set of latents kept (match threshold {theta}; lower = the set carries more)",
                 fontsize=11, x=0.02, ha="left", y=1.0)
    fig.savefig(out / "ablation_sets.png")
    plt.close(fig)


def main():
    runs, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for f in (stability_figure, ev_figure, similarity_figure, pareto_figures, ablation_figure):
        f(runs, out)
    print("wrote", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
