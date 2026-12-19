"""The seed-study pipeline on fabricated runs with planted structure.

Each fabricated run has, in a D = 300 dimensional space:
  * 20 latents shared by every run (small noise, shuffled order): should be 'stable';
  * 30 latents drawn at random inside one fixed 15-dimensional subspace, redrawn per run:
    individually unmatched, but their span is the same in every run;
  * optionally 30 latents drawn at random from the whole space: unmatched and no shared span.
"""
import pytest
import torch

from seedstab import study
from seedstab import subspace as ss

D, N_SHARED, N_SUB, SUB_DIM, N_RUNS = 300, 20, 30, 15, 4


def _unit(x):
    return x / x.norm(dim=1, keepdim=True)


def _runs(with_noise_group: bool, seed=0):
    g = torch.Generator().manual_seed(seed)
    shared = _unit(torch.randn(N_SHARED, D, generator=g))
    basis, _ = torch.linalg.qr(torch.randn(D, SUB_DIM, generator=g))
    runs, labels = [], []
    for _ in range(N_RUNS):
        parts = [_unit(shared + 0.01 * torch.randn(N_SHARED, D, generator=g)),
                 _unit(torch.randn(N_SUB, SUB_DIM, generator=g) @ basis.T)]
        lab = [0] * N_SHARED + [1] * N_SUB
        if with_noise_group:
            parts.append(_unit(torch.randn(N_SUB, D, generator=g)))
            lab += [2] * N_SUB
        X = torch.cat(parts)
        perm = torch.randperm(len(X), generator=g)
        scale = torch.rand(len(X), generator=g) + 0.5           # norms must not matter
        runs.append((X * scale[:, None])[perm])
        labels.append(torch.tensor(lab)[perm])
    grams = {(a, s): runs[a] @ runs[s].T for a in range(N_RUNS) for s in range(N_RUNS)}
    return grams, labels


@pytest.mark.parametrize("with_noise_group", [False, True])
def test_planted_stable_latents_are_recovered(with_noise_group):
    grams, labels = _runs(with_noise_group)
    best = study.best_matches(grams, N_RUNS, absolute=False)
    sets = study.sets_at(best, theta=0.7)
    for a in range(N_RUNS):
        assert set(sets[a]["stable"].tolist()) == set(torch.nonzero(labels[a] == 0).flatten().tolist())
        # random latents inside a 15-dimensional subspace sometimes pass 0.7 by chance in some
        # run, so the unstable set is a subset of the non-shared latents, not all of them
        planted_other = set(torch.nonzero(labels[a] != 0).flatten().tolist())
        assert set(sets[a]["unstable"].tolist()) <= planted_other
        assert len(sets[a]["unstable"]) > 0.5 * len(planted_other)
    total = len(labels[0])
    row = [r for r in study.stability_table(best, [0.3, 0.7, 0.9]) if r["theta"] == 0.7][0]
    assert row["stable"]["mean"] == pytest.approx(N_SHARED / total) and row["stable"]["sd"] == pytest.approx(0)
    assert 0.5 * (1 - N_SHARED / total) < row["unstable"]["mean"] <= 1 - N_SHARED / total
    for r in study.hungarian_check(grams, N_RUNS, False, [0.7]):
        assert r["iou@0.7"] == pytest.approx(1.0)


def test_unstable_latents_in_a_shared_subspace_show_high_cross_ev():
    grams, _ = _runs(with_noise_group=False)
    sets = study.sets_at(study.best_matches(grams, N_RUNS, False), 0.7)
    ev = study.ev_curves(grams, sets, N_RUNS, ranks=[5, SUB_DIM, 20], subsamples=5)
    assert ev["size"] == N_SHARED
    at = ev["ranks"].index(SUB_DIM)
    assert ev["cross/unstable"]["mean"][at] == pytest.approx(1.0, abs=1e-6)       # same span, different latents
    assert ev["within/unstable"]["mean"][at] == pytest.approx(1.0, abs=1e-6)
    assert ev["cross/stable"]["mean"][-1] > 0.9                                   # same latents plus noise
    # controls: other latents of the anchor explain the unstable set far less
    assert ev["stable->unstable"]["mean"][at] < 0.2
    assert ev["random_latents->unstable"]["mean"][at] < ev["cross/unstable"]["mean"][at] - 0.2
    assert ss.random_subspace_ev(SUB_DIM, D) == pytest.approx(0.05)


def test_unstable_latents_with_no_shared_subspace_show_chance_cross_ev():
    """Only the whole-space random group as 'unstable': cross EV sits at the r / D chance level."""
    g = torch.Generator().manual_seed(3)
    shared = _unit(torch.randn(N_SHARED, D, generator=g))
    runs = [torch.cat([_unit(shared + 0.01 * torch.randn(N_SHARED, D, generator=g)),
                       _unit(torch.randn(N_SUB, D, generator=g))]) for _ in range(N_RUNS)]
    grams = {(a, s): runs[a] @ runs[s].T for a in range(N_RUNS) for s in range(N_RUNS)}
    sets = study.sets_at(study.best_matches(grams, N_RUNS, False), 0.7)
    ev = study.ev_curves(grams, sets, N_RUNS, ranks=[SUB_DIM], subsamples=20)
    assert ev["cross/unstable"]["mean"][0] == pytest.approx(ss.random_subspace_ev(SUB_DIM, D), abs=0.02)
    assert ev["within/unstable"]["mean"][0] > 0.7


def test_set_effective_rank_separates_low_rank_unstable_set():
    grams, _ = _runs(with_noise_group=False)
    sets = study.sets_at(study.best_matches(grams, N_RUNS, False), 0.7)
    er = study.set_effective_ranks(grams, sets, N_RUNS, subsamples=5)
    assert er["unstable"]["mean"] <= SUB_DIM + 1e-6 < er["stable"]["mean"]


def test_global_similarity_and_sign_handling():
    grams, _ = _runs(with_noise_group=True)
    rows = study.global_similarity(grams, N_RUNS, sim_h_topk=None)
    assert len(rows) == N_RUNS * (N_RUNS - 1) // 2 and all(0 < r["paper_eq5"] < 1 for r in rows)
    # flip the sign of every latent of run 1: raw cosine loses all matches, |cosine| keeps them
    flipped = dict(grams)
    for s in range(N_RUNS):
        if s != 1:
            flipped[(1, s)], flipped[(s, 1)] = -grams[(1, s)], -grams[(s, 1)]
    raw = study.stability_table(study.best_matches(flipped, N_RUNS, absolute=False), [0.7])[0]
    ab = study.stability_table(study.best_matches(flipped, N_RUNS, absolute=True), [0.7])[0]
    assert raw["stable"]["mean"] == 0 and ab["stable"]["mean"] == pytest.approx(N_SHARED / (N_SHARED + 2 * N_SUB))


def test_null_calibration():
    g = torch.Generator().manual_seed(0)
    runs = [_unit(torch.randn(200, D, generator=g)) for _ in range(3)]
    grams = {(a, s): runs[a] @ runs[s].T for a in range(3) for s in range(3)}
    q = study.null_calibration(study.best_matches(grams, 3, absolute=True))
    assert 0.1 < q["0.5"] < q["0.999"] <= q["1.0"] < 0.5        # far below any match threshold


def test_shared_component_inflates_matches_and_centering_removes_it():
    """Every latent = one common direction + a small individual part. Raw cosines are all
    high, so everything 'matches' although only the 20 planted latents are shared between
    runs. After centring, the planted structure is recovered."""
    g = torch.Generator().manual_seed(5)
    common = _unit(torch.randn(1, D, generator=g))
    g2 = torch.Generator().manual_seed(0)
    shared = _unit(torch.randn(N_SHARED, D, generator=g2))
    basis, _ = torch.linalg.qr(torch.randn(D, SUB_DIM, generator=g2))
    X, lab = [], []
    for _ in range(N_RUNS):
        parts = [_unit(shared + 0.01 * torch.randn(N_SHARED, D, generator=g2)),
                 _unit(torch.randn(N_SUB, D, generator=g2))]
        x = torch.cat(parts)
        X.append(_unit(3.0 * common + x))
        lab.append(torch.tensor([0] * N_SHARED + [2] * N_SUB))
    grams = {(a, s): X[a] @ X[s].T for a in range(N_RUNS) for s in range(N_RUNS)}
    raw = study.stability_table(study.best_matches(grams, N_RUNS, absolute=False), [0.7])[0]
    assert raw["stable"]["mean"] == 1.0                              # the shared component makes everything match
    red = study.redundancy(grams, N_RUNS, absolute=False)
    assert red["within_mean"]["mean"] > 0.8 and red["cross_mean"]["mean"] > 0.8
    cg = study.center_grams(grams, N_RUNS)
    best = study.best_matches(cg, N_RUNS, absolute=False)
    sets = study.sets_at(best, 0.7)
    for a in range(N_RUNS):
        assert set(sets[a]["stable"].tolist()) == set(torch.nonzero(lab[a] == 0).flatten().tolist())
    assert study.redundancy(cg, N_RUNS, absolute=False)["within_mean"]["mean"] < 0.05


def test_mutual_matching_stops_many_to_one():
    """Three anchor latents all close to one latent of the other run: max-matching counts
    three matches, mutual matching one."""
    g = torch.Generator().manual_seed(2)
    target = _unit(torch.randn(1, D, generator=g))
    a = _unit(target + 0.3 * _unit(torch.randn(3, D, generator=g)))
    b = torch.cat([target, _unit(torch.randn(4, D, generator=g))])
    cos = a @ b.T
    from seedstab import stability as st
    assert (st.best_match(cos) >= 0.7).sum() == 3
    assert (st.mutual_best_match(cos) >= 0.7).sum() == 1


def test_hungarian_pairs_duplicates_and_redundancy_counts_them():
    """Run A and run B each hold the same 10 features twice (near-duplicates) plus 10
    unrelated latents. Max-matching and optimal one-to-one matching both find all 20
    duplicated latents; mutual matching finds only about half of them. The redundancy
    report sees the duplicates."""
    g = torch.Generator().manual_seed(3)
    feats = _unit(torch.randn(10, D, generator=g))

    def run():
        dup = torch.cat([feats, feats])
        return torch.cat([_unit(dup + 0.005 * torch.randn(20, D, generator=g)), _unit(torch.randn(10, D, generator=g))])

    X = [run(), run()]
    grams = {(a, s): X[a] @ X[s].T for a in range(2) for s in range(2)}
    at = lambda best: (best[0][0][:20] >= 0.7).sum().item()
    assert at(study.best_matches(grams, 2, False)) == 20
    assert at(study.best_matches_hungarian(grams, 2, False)) == 20
    assert at(study.best_matches_mutual(grams, 2, False)) < 16
    assert (study.best_matches_hungarian(grams, 2, False)[0][0][20:] < 0.7).all()
    red = study.redundancy(grams, 2, False)
    assert abs(red["has_duplicate@0.95"]["mean"] - 20 / 30) < 1e-9
    assert abs(red["distinct_share@0.95"]["mean"] - 20 / 30) < 1e-9      # 10 merged features + 10 singletons


def test_dedup_counts_each_duplicated_feature_once():
    """Run A: 10 shared features, each present 3 times, plus 30 unshared latents.
    Run B: the 10 shared features once, plus 30 unshared latents. Per latent, 30 of 60 in A
    are stable; per distinct latent, 10 of 40."""
    g = torch.Generator().manual_seed(4)
    feats = _unit(torch.randn(10, D, generator=g))
    A = torch.cat([_unit(torch.cat([feats] * 3) + 0.005 * torch.randn(30, D, generator=g)), _unit(torch.randn(30, D, generator=g))])
    B = torch.cat([_unit(feats + 0.005 * torch.randn(10, D, generator=g)), _unit(torch.randn(30, D, generator=g))])
    X = [A * 2.0, B]
    grams = {(a, s): X[a] @ X[s].T for a in range(2) for s in range(2)}
    raw = study.stability_table(study.best_matches(grams, 2, False), [0.7])[0]
    assert abs(raw["stable"]["mean"] - (0.5 + 0.25) / 2) < 1e-9                  # A: 30/60, B: 10/40
    dd = study.dedup_stability(grams, 2, False, 0.9, [0.7])
    assert dd["distinct_counts"] == [40, 40]
    assert abs(dd["stability"][0]["stable"]["mean"] - 0.25) < 1e-9
    assert dd["largest_direct_neighbourhood"] == [3, 1]
