# Seed stability and sparsity-matched comparison of bilinear autoencoders

Extends Dooms, Gauderis et al., "Bilinear autoencoders find interpretable manifolds"
(arXiv 2605.08891) with two measurements the paper does not report:

1. **Seed reproducibility.** Train the composite bilinear autoencoder and a TopK SAE with
   five init seeds each (same data, same order) and measure, as Gerasimov et al.
   (arXiv 2606.12138) did for SAEs, which latents reappear across seeds and whether the ones
   that do not still span a reproducible subspace.
2. **Sparsity-matched comparison.** Hoyer density computed the same way on both model types,
   and an L0 obtained by switching bilinear latents off after training.

Status and results: see [RESULTS.md](RESULTS.md). Plan: [PLAN.md](PLAN.md). What the code and
papers say that differs from the plan: [NOTES.md](NOTES.md). Predictions written before the
runs: [PREDICTIONS.md](PREDICTIONS.md).

## Layout

```text
src/seedstab/     forms.py      Gram matrices between runs without building d x d forms
                  stability.py  reappearance scores, one-to-one matching
                  subspace.py   Sim_F, cross-seed explained variance, effective rank
                  study.py      the seed study on top of those
                  sparsity.py   Hoyer density, product-space error, post-hoc switching off
                  evaluate.py   one autoencoder on a fixed activation set
                  sae.py        standard TopK SAE for the fair-baseline check
scripts/          extract_eval.py, extract_train.py, cache_head.py, eval_recon.py,
                  seed_study.py, posthoc.py, train_sae.py, table.py
infra/gpu_run.sh  every GPU stage, re-runnable
tests/            unit tests against explicit d x d computation, and fabricated-data tests
runs/             JSON record per evaluation / study
```

The authors' code is used unmodified at commit `9521b89` of github.com/tdooms/manifolds,
cloned into `third_party/manifolds` (not committed here).

## Reproduce

```bash
git clone https://github.com/tdooms/manifolds third_party/manifolds
git -C third_party/manifolds checkout 9521b897496b0287af0203415dbc127b4b74ca66
pip install -r requirements.txt        # analysis only (CPU is enough for the tests)
python -m pytest tests -q
bash infra/gpu_run.sh setup && bash infra/gpu_run.sh phase0   # on a GPU machine
```
