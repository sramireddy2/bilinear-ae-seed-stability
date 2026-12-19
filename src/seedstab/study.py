"""The seed study: latent-level and subspace-level reproducibility across runs.

Input is the raw Gram of every ordered pair of runs, `grams[(a, s)]` of shape (k_a, k_s),
including a == s. For bilinear runs these are Grams of the symmetric forms; for SAEs,
Grams of decoder directions. Everything downstream is identical for the two model types
except `absolute`: bilinear matching uses |cosine| because a form's sign is a gauge freedom.

Stable / unstable sets are defined per anchor run a from its matches in all other runs.
"""
from __future__ import annotations

import itertools

import torch
from torch import Tensor

from seedstab import stability as st
from seedstab import subspace as ss
from seedstab.forms import cosine


def cos_matrix(grams: dict, a: int, s: int, absolute: bool) -> Tensor:
    c = cosine(grams[(a, s)], grams[(a, a)].diag(), grams[(s, s)].diag())
    return c.abs() if absolute else c


def best_matches(grams: dict, n_runs: int, absolute: bool) -> dict[int, Tensor]:
    """best[a] is (n_runs - 1, k_a): best cosine of each latent of a in each other run."""
    return {a: torch.stack([st.best_match(cos_matrix(grams, a, s, absolute))
                            for s in range(n_runs) if s != a]) for a in range(n_runs)}


def best_matches_mutual(grams: dict, n_runs: int, absolute: bool) -> dict[int, Tensor]:
    """As `best_matches`, but a match must be mutual (one-to-one); see st.mutual_best_match."""
    return {a: torch.stack([st.mutual_best_match(cos_matrix(grams, a, s, absolute))
                            for s in range(n_runs) if s != a]) for a in range(n_runs)}


def best_matches_hungarian(grams: dict, n_runs: int, absolute: bool) -> dict[int, Tensor]:
    """As `best_matches`, with the optimal one-to-one assignment between each pair of runs
    (maximum total cosine). Unlike mutual matching, two near-duplicate latents in one run
    can each be paired with one of two near-duplicates in the other."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    rows_out = {a: {} for a in range(n_runs)}
    for a in range(n_runs):
        for s in range(a + 1, n_runs):
            c = cos_matrix(grams, a, s, absolute).double().cpu().numpy()
            r, col = linear_sum_assignment(c, maximize=True)
            va, vs = np.full(c.shape[0], -1.0), np.full(c.shape[1], -1.0)
            va[r], vs[col] = c[r, col], c[r, col]
            rows_out[a][s], rows_out[s][a] = torch.from_numpy(va), torch.from_numpy(vs)
    return {a: torch.stack([rows_out[a][s] for s in range(n_runs) if s != a]) for a in range(n_runs)}


def representatives(grams: dict, a: int, absolute: bool, level: float) -> Tensor:
    """Merge near-duplicate latents of run a: latents joined by a chain of cosines >= level
    form one group, represented by its largest-norm member. Returns the sorted indices of
    the representatives."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    c = cos_matrix(grams, a, a, absolute)
    k = c.shape[0]
    i, j = (t.cpu().numpy() for t in torch.nonzero(c >= level, as_tuple=True))
    _, lab = connected_components(coo_matrix((torch.ones(len(i)).numpy(), (i, j)), shape=(k, k)), directed=False)
    lab = torch.from_numpy(lab).long()
    norm = grams[(a, a)].diag().double().cpu()
    order = torch.argsort(norm, descending=True)            # first occurrence of a group = its largest member
    seen = torch.zeros(int(lab.max()) + 1, dtype=torch.bool)
    keep = []
    for idx in order.tolist():
        if not seen[lab[idx]]:
            seen[lab[idx]] = True
            keep.append(idx)
    return torch.tensor(sorted(keep))


def dedup_stability(grams: dict, n_runs: int, absolute: bool, level: float, thetas) -> dict:
    """Stability table over distinct latents: near-duplicates within each run are merged
    first (`representatives`), then the usual many-to-one matching is applied."""
    reps = [representatives(grams, a, absolute, level) for a in range(n_runs)]
    sub = {(a, s): grams[(a, s)][reps[a].to(grams[(a, s)].device)][:, reps[s].to(grams[(a, s)].device)]
           for a in range(n_runs) for s in range(n_runs)}
    k = [grams[(a, a)].shape[0] for a in range(n_runs)]
    sizes = [len(r) for r in reps]
    largest = []
    for a in range(n_runs):
        c = cos_matrix(grams, a, a, absolute)
        largest.append(int((c[reps[a].to(c.device)] >= level).sum(1).max().item()))
    return {"level": level, "distinct": _mean_sd([n / kk for n, kk in zip(sizes, k)]), "distinct_counts": sizes,
            "largest_direct_neighbourhood": largest,
            "stability": st_table(sub, n_runs, absolute, thetas)}


def st_table(grams: dict, n_runs: int, absolute: bool, thetas) -> list:
    return stability_table(best_matches(grams, n_runs, absolute), thetas)


def center_grams(grams: dict, n_runs: int) -> dict:
    """Grams of the latents after each is scaled to unit norm and the run's mean latent is
    subtracted. Removes any component shared by all latents of a run (for bilinear forms,
    for example a common multiple of the identity), which would otherwise raise every
    cosine. (u_i - mean_a) . (v_j - mean_s) = C_ij - rowmean_i - colmean_j + mean."""
    out = {}
    for (a, s), g in grams.items():
        c = g.double() / (grams[(a, a)].diag().double().clamp_min(1e-30).sqrt()[:, None]
                          * grams[(s, s)].diag().double().clamp_min(1e-30).sqrt()[None, :])
        out[(a, s)] = (c - c.mean(1, keepdim=True) - c.mean(0, keepdim=True) + c.mean()).float()
    return out


def redundancy(grams: dict, n_runs: int, absolute: bool) -> dict:
    """How similar are different latents to each other, within a run and across runs?

    * `within_nn`: quantiles of each latent's largest cosine with another latent of its own
      run. If this is as high as the cross-run best match, a cross-run "match" does not
      single out one feature.
    * `within_mean`, `cross_mean`: mean cosine (absolute value for forms) over all pairs of
      distinct latents within a run / all pairs across two runs. Near 0 for unrelated
      latents in a high-dimensional space; a large value means a shared component.
    * `cross_beats_within`: share of latents whose best match in another run exceeds their
      nearest neighbour in their own run.
    """
    qs = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float64)
    nn_all, within, cross, beats = [], [], [], []
    for a in range(n_runs):
        c = cos_matrix(grams, a, a, absolute).double().clone()
        k = c.shape[0]
        within.append(((c.sum() - c.diag().sum()) / (k * (k - 1))).item())
        c.fill_diagonal_(-1.0)
        nn = c.max(1).values
        nn_all.append(nn)
        for s in range(n_runs):
            if s != a:
                cs = cos_matrix(grams, a, s, absolute).double()
                cross.append(cs.mean().item())
                beats.append((cs.max(1).values > nn).double().mean().item())
    out = {"within_nn_quantiles": {str(q.item()): v.item() for q, v in zip(qs, torch.quantile(torch.cat(nn_all), qs))},
           "within_mean": _mean_sd(within), "cross_mean": _mean_sd(cross),
           "cross_beats_within": _mean_sd(beats)}
    # near-duplicates: latents with another latent of the same run above a cosine level, and
    # the number of distinct latents left when such pairs are merged (connected components)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    for level in (0.7, 0.9, 0.95):
        out[f"has_duplicate@{level}"] = _mean_sd([(nn >= level).double().mean().item() for nn in nn_all])
        comps = []
        for a in range(n_runs):
            c = cos_matrix(grams, a, a, absolute)
            i, j = (t.cpu() for t in torch.nonzero(c >= level, as_tuple=True))
            k = c.shape[0]
            comps.append(connected_components(coo_matrix((torch.ones(len(i)).numpy(), (i.numpy(), j.numpy())), shape=(k, k)),
                                              directed=False)[0] / k)
        out[f"distinct_share@{level}"] = _mean_sd(comps)
    return out


def _mean_sd(vals: list[float]) -> dict[str, float]:
    t = torch.tensor(vals, dtype=torch.float64)
    return {"mean": t.mean().item(), "sd": t.std().item() if len(vals) > 1 else 0.0, "n": len(vals)}


def stability_table(best: dict[int, Tensor], thetas, eps: float = 0.05) -> list[dict]:
    """Stable / unstable fraction at each theta: mean and sd over the choice of anchor."""
    rows = []
    for t in thetas:
        fr = [st.fractions(st.p_hat(b, float(t)), eps) for b in best.values()]
        rows.append({"theta": float(t), **{k: _mean_sd([f[k] for f in fr]) for k in ("stable", "unstable", "mean_p")}})
    return rows


def sets_at(best: dict[int, Tensor], theta: float, eps: float = 0.05) -> dict[int, dict[str, Tensor]]:
    out = {}
    for a, b in best.items():
        p = st.p_hat(b, theta)
        out[a] = {"stable": torch.nonzero(p >= 1 - eps).flatten(),
                  "unstable": torch.nonzero(p <= eps).flatten(), "p_hat": p}
    return out


def hungarian_check(grams: dict, n_runs: int, absolute: bool, thetas, anchor: int = 0) -> list[dict]:
    """IoU between max-matching and one-to-one matching, anchor vs each other run."""
    rows = []
    for s in range(n_runs):
        if s == anchor:
            continue
        c = cos_matrix(grams, anchor, s, absolute)
        best, assigned = st.best_match(c), st.hungarian(c)
        rows.append({"other": s, **{f"iou@{t}": st.match_iou(best, assigned, float(t)) for t in thetas},
                     "mean_assigned_cos": assigned.mean().item()})
    return rows


def global_similarity(grams: dict, n_runs: int, sim_h_topk: int | None = 1024) -> list[dict]:
    rows = []
    for a, s in itertools.combinations(range(n_runs), 2):
        row = {"a": a, "s": s, **ss.sim_f(grams[(a, s)], grams[(a, a)], grams[(s, s)])}
        if sim_h_topk:
            row["sim_h_code"] = ss.sim_h_code(grams[(a, s)], grams[(a, a)], grams[(s, s)], topk=sim_h_topk)
        rows.append(row)
    return rows


# Device for the eigendecompositions of the set Grams (the full Grams stay on the CPU).
DEVICE = "cpu"


def _unit(g_aa: Tensor, g_sa: Tensor, da: Tensor, ds: Tensor, ia: Tensor, is_: Tensor) -> tuple[Tensor, Tensor]:
    """Grams of unit-normalised latents restricted to index sets (anchor ia, other is_)."""
    na, ns = da[ia].clamp_min(1e-30).sqrt(), ds[is_].clamp_min(1e-30).sqrt()
    return ((g_aa[ia][:, ia] / (na[:, None] * na[None, :])).to(DEVICE),
            (g_sa[is_][:, ia] / (ns[:, None] * na[None, :])).to(DEVICE))


def ev_curves(grams: dict, sets: dict, n_runs: int, ranks: list[int], *, size: int | None = None,
              subsamples: int = 10, seed: int = 0, max_pairs: int | None = None) -> dict:
    """Cross-run and within-run explained variance for the stable and unstable sets, plus
    two controls built from the same runs:

    * `random_latents`: anchor set replaced by a random set of anchor latents of the same
      size (is the unstable subspace specifically reproducible, or would any latents do?);
    * `stable->unstable`: anchor's stable set explaining the other run's unstable set.

    Sets are size-matched to `size` (default: the smallest set over runs and both labels)
    by averaging over `subsamples` random subsamples. Ranks above `size` are dropped.
    Returns {label: {"ranks": [...], "mean": [...], "sd": [...]}} over ordered run pairs.
    """
    gen = torch.Generator().manual_seed(seed)
    if size is None:
        size = min(len(sets[a][lab]) for a in range(n_runs) for lab in ("stable", "unstable"))
    if size < 2:
        return {"size": size, "note": "a stable or unstable set is empty at this threshold"}
    ranks = [r for r in ranks if r <= size]
    idx = torch.tensor(ranks) - 1
    pairs = [(a, s) for a in range(n_runs) for s in range(n_runs) if a != s][:max_pairs]
    acc: dict[str, list[Tensor]] = {}

    def add(label, curve):
        acc.setdefault(label, []).append(curve.cpu()[idx])

    for a, s in pairs:
        da, ds = grams[(a, a)].diag(), grams[(s, s)].diag()
        g_sa = grams[(s, a)] if (s, a) in grams else grams[(a, s)].T
        k_a = grams[(a, a)].shape[0]
        for _ in range(subsamples):
            sub = {lab: {r: ss.subsample(sets[r][lab], size, gen) for r in (a, s)} for lab in ("stable", "unstable")}
            for lab in ("stable", "unstable"):
                ia, is_ = sub[lab][a], sub[lab][s]
                gaa, gsa = _unit(grams[(a, a)], g_sa, da, ds, ia, is_)
                add(f"cross/{lab}", ss.ev_cross(gaa, gsa, float(len(is_))))
                add(f"within/{lab}", ss.ev_within(gaa))
                rnd = torch.randperm(k_a, generator=gen)[:size]
                gaa_r, gsa_r = _unit(grams[(a, a)], g_sa, da, ds, rnd, is_)
                add(f"random_latents->{lab}", ss.ev_cross(gaa_r, gsa_r, float(len(is_))))
            gaa, gsa = _unit(grams[(a, a)], g_sa, da, ds, sub["stable"][a], sub["unstable"][s])
            add("stable->unstable", ss.ev_cross(gaa, gsa, float(size)))
    out = {"size": size, "ranks": ranks, "pairs": len(pairs), "subsamples": subsamples}
    for label, curves in acc.items():
        c = torch.stack(curves)
        out[label] = {"mean": c.mean(0).tolist(), "sd": c.std(0).tolist()}
    return out


def set_effective_ranks(grams: dict, sets: dict, n_runs: int, *, size: int | None = None,
                        subsamples: int = 10, seed: int = 0) -> dict:
    """Effective rank of the stable and unstable sets, size-matched (Gerasimov App. F.1)."""
    gen = torch.Generator().manual_seed(seed)
    if size is None:
        size = min(len(sets[a][lab]) for a in range(n_runs) for lab in ("stable", "unstable"))
    if size < 2:
        return {"size": size}
    out = {"size": size}
    for lab in ("stable", "unstable"):
        vals = []
        for a in range(n_runs):
            d = grams[(a, a)].diag()
            for _ in range(subsamples):
                ia = ss.subsample(sets[a][lab], size, gen)
                vals.append(ss.effective_rank(_unit(grams[(a, a)], grams[(a, a)], d, d, ia, ia)[0]))
        out[lab] = _mean_sd(vals)
    return out


def null_calibration(null_best: dict[int, Tensor], quantiles=(0.5, 0.99, 0.999, 1.0)) -> dict:
    """Distribution of best-match cosines between unrelated (untrained) runs."""
    allv = torch.cat([b.flatten() for b in null_best.values()]).double()
    return {str(q): torch.quantile(allv, q).item() for q in quantiles}
