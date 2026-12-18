"""Print the evaluation records under a folder as a table, or pick a learning rate.

    python scripts/table.py runs/phase0
    python scripts/table.py --best-lr WEIGHTS_ROOT standard 32      # prints the lr with lowest validation error
"""
import json
import pathlib
import sys


def best_lr(root: pathlib.Path, variant: str, k: int) -> str:
    rows = []
    for log in root.glob("topk*adam*/train_log.json"):
        rec = json.loads(log.read_text())
        cfg = json.loads((log.parent / "config.json").read_text())
        if rec["variant"] == variant and cfg["k"] == k:
            rows.append((rec["val_mse_vector"], rec["lr"]))
    assert rows, f"no {variant} runs at k={k} under {root}"
    return f"{min(rows)[1]:g}"


def table(root: pathlib.Path) -> None:
    print(f"{'set':<12} {'model':<46} {'tokens':>7} {'NMSE(product)':>14} {'sem':>7} {'sym.dec':>8} {'NMSE(vec)':>10} "
          f"{'Hoyer/latent':>12} {'Hoyer/token':>11} {'L0':>6} {'dead':>5}")
    for path in sorted(root.rglob("*.json")):
        try:
            rec = json.loads(path.read_text())
            m = rec["metrics"]
        except (KeyError, json.JSONDecodeError):
            continue
        if m["kind"].startswith("topk"):
            prod, sym, vec = m["nmse_product"], "", f"{m['nmse_vector']['mean']:.4f}"
            l0, dead = f"{m['l0']['mean']:.1f}", m["never_fired"]
        else:
            prod, sym, vec = m["nmse_product_as_trained"], f"{m['nmse_product_symmetrised_decoder']['mean']:.4f}", ""
            l0, dead = "", m["dead_forms"]
        print(f"{path.parent.name:<12} {path.stem:<46} {m['tokens']:>7} {prod['mean']:>14.4f} {prod['sem']:>7.4f} {sym:>8} "
              f"{vec:>10} {m['hoyer_latent_batch']['alive_only']:>12.4f} {m['hoyer_token']['mean']:>11.4f} {l0:>6} {dead:>5}")


if __name__ == "__main__":
    if sys.argv[1] == "--best-lr":
        print(best_lr(pathlib.Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])))
    else:
        table(pathlib.Path(sys.argv[1]))
