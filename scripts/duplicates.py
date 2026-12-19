"""Near-duplicate latents inside one bilinear autoencoder: how many, with which sign, and why.

    python scripts/duplicates.py --runs W/composite-...-seed0 W/composite-...-seed1 --out runs/seed_study/composite_duplicates.json

For each run:
  * each latent's nearest neighbour among the other latents of the same run (largest
    |cosine| between symmetric forms), and the sign of that cosine;
  * for cosine levels 0.8, 0.9, 0.95: the share of latents with such a neighbour, the share
    of those neighbours with a negative cosine, the number of groups after merging, and the
    largest group;
  * the role of the mixing matrix C (`down`): for a latent i, hidden unit j contributes
    |C_ij| * ||sym(l_j r_j^T)||_F to its form. The "top unit" of a latent is the hidden unit
    with the largest contribution, and its "top share" is that contribution over the sum.
    Reported: how often a latent and its nearest neighbour have the same top unit, for
    near-duplicate pairs and for all pairs; how many latents share their top unit with
    another latent; the number of hidden units no latent uses.
"""
import argparse
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "manifolds" / "src"))


def one_run(path, device):
    from autoencoders import Autoencoder
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from seedstab.forms import Bilinear, bilinear_gram, cosine, sym_gram

    ae = Autoencoder.from_path(path).float()
    w = Bilinear.from_ae(ae, dtype=torch.float32, device=device)
    g = sym_gram(*bilinear_gram(w, w)).cpu()
    c = cosine(g, g.diag(), g.diag()).double()
    k = c.shape[0]
    c.fill_diagonal_(0.0)
    nn_abs, nn_idx = c.abs().max(1)
    nn_sign = torch.sign(c[torch.arange(k), nn_idx])

    # per-latent top hidden unit, from C and the norms of the hidden units' symmetric forms
    L, R = ae.left.weight.detach().double(), ae.right.weight.detach().double()
    # ||sym(l r^T)||_F^2 = (|l|^2 |r|^2 + (l.r)^2) / 2
    unit_norm = (((L * L).sum(1) * (R * R).sum(1) + (L * R).sum(1) ** 2) / 2).sqrt()
    C = ae.down.weight.detach().double()
    contrib = C.abs() * unit_norm[None, :]
    top_val, top_unit = contrib.max(1)
    top_share = top_val / contrib.sum(1).clamp_min(1e-30)
    same_top = top_unit == top_unit[nn_idx]
    # cosine of each form with the identity (the form that reads ||x||^2, a constant when the
    # activations are normalised): tr(W_i) / (||W_i||_F sqrt(d)), tr(W_i) = sum_j C_ij (l_j . r_j)
    trace = C @ (L * R).sum(1)
    cos_identity = (trace / (g.diag().double().clamp_min(1e-30).sqrt() * L.shape[1] ** 0.5)).abs()
    counts = torch.bincount(top_unit, minlength=C.shape[1])
    shares_top = counts[top_unit] > 1

    out = {"run": pathlib.Path(path).name, "latents": k, "hidden_units": C.shape[1],
           "nonzeros_in_C": int((C != 0).sum()), "hidden_units_unused": int(((C != 0).sum(0) == 0).sum()),
           "hidden_units_that_are_some_latents_top_unit": int((counts > 0).sum()),
           "latents_sharing_their_top_unit": shares_top.double().mean().item(),
           "top_share_quantiles": {str(q): torch.quantile(top_share, q).item() for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
           "nearest_neighbour_quantiles": {str(q): torch.quantile(nn_abs, q).item() for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
           "same_top_unit_as_nearest_neighbour_all": same_top.double().mean().item(),
           "abs_cosine_with_identity_quantiles": {str(q): torch.quantile(cos_identity, q).item() for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
           "share_with_identity_cosine_above_0.5": (cos_identity > 0.5).double().mean().item(),
           "levels": {}}
    for level in (0.8, 0.9, 0.95):
        dup = nn_abs >= level
        i, j = torch.nonzero(c.abs() >= level, as_tuple=True)
        ncomp, lab = connected_components(coo_matrix((torch.ones(len(i)).numpy(), (i.numpy(), j.numpy())), shape=(k, k)),
                                          directed=False)
        sizes = torch.bincount(torch.from_numpy(lab).long())
        pair_sign = torch.sign(c[i, j])
        out["levels"][str(level)] = {
            "has_duplicate": dup.double().mean().item(),
            "negative_among_duplicate_pairs": (pair_sign < 0).double().mean().item() if len(i) else float("nan"),
            "same_top_unit_among_duplicates": same_top[dup].double().mean().item() if dup.any() else float("nan"),
            "same_top_unit_among_non_duplicates": same_top[~dup].double().mean().item(),
            "top_share_median_duplicates": top_share[dup].median().item() if dup.any() else float("nan"),
            "top_share_median_non_duplicates": top_share[~dup].median().item(),
            "groups": int(ncomp), "distinct_share": ncomp / k, "largest_group": int(sizes.max()),
            "group_size_counts": {str(s): int((sizes == s).sum()) for s in (1, 2, 3, 4)} | {"5+": int((sizes >= 5).sum())},
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    runs = [one_run(p, args.device) for p in args.runs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"runs": runs}, indent=1))
    for r in runs:
        print(f"=== {r['run']}: {r['latents']} latents, {r['hidden_units']} hidden units, {r['nonzeros_in_C']} nonzeros in C, "
              f"{r['hidden_units_unused']} hidden units unused, {r['hidden_units_that_are_some_latents_top_unit']} are some latent's top unit")
        print(f"  latents sharing their top unit with another latent: {r['latents_sharing_their_top_unit']:.3f}; "
              f"top share quantiles {({k: round(v, 3) for k, v in r['top_share_quantiles'].items()})}")
        print(f"  nearest neighbour |cosine| quantiles {({k: round(v, 3) for k, v in r['nearest_neighbour_quantiles'].items()})}; "
              f"same top unit as nearest neighbour (all latents) {r['same_top_unit_as_nearest_neighbour_all']:.3f}")
        print(f"  |cosine| with the identity form, quantiles {({k: round(v, 3) for k, v in r['abs_cosine_with_identity_quantiles'].items()})}; "
              f"share above 0.5: {r['share_with_identity_cosine_above_0.5']:.3f}")
        for lv, d in r["levels"].items():
            print(f"  level {lv}: {d['has_duplicate']:.3f} have a duplicate; negative cosine in {d['negative_among_duplicate_pairs']:.3f} of pairs; "
                  f"same top unit {d['same_top_unit_among_duplicates']:.3f} (others {d['same_top_unit_among_non_duplicates']:.3f}); "
                  f"top share median {d['top_share_median_duplicates']:.3f} (others {d['top_share_median_non_duplicates']:.3f}); "
                  f"{d['groups']} groups ({d['distinct_share']:.3f}), largest {d['largest_group']}, sizes {d['group_size_counts']}")


if __name__ == "__main__":
    main()
