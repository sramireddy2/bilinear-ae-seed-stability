# Seed stability and sparsity-matched comparison of bilinear autoencoders

Extends Dooms, Gauderis et al., "Bilinear autoencoders find interpretable manifolds"
(arXiv 2605.08891) with two measurements the paper does not report:

1. **Seed reproducibility.** Train the composite bilinear autoencoder and a TopK SAE with
   five init seeds each (same data, same order) and measure, as Gerasimov et al.
   (arXiv 2606.12138) did for SAEs, which latents reappear across seeds and whether the ones
   that do not still span a reproducible subspace.
2. **Sparsity-matched comparison.** Hoyer density computed the same way on both model types,
   and an L0 obtained by switching bilinear latents off after training.

Write-up with figures: [WRITEUP.md](WRITEUP.md). Full tables: [RESULTS.md](RESULTS.md).
Plan: [PLAN.md](PLAN.md). What the code and papers say that differs from the plan:
[NOTES.md](NOTES.md). Predictions written before the runs: [PREDICTIONS.md](PREDICTIONS.md).
What went wrong along the way: [POSTMORTEM.md](POSTMORTEM.md).

## Layout

```text
src/seedstab/     forms.py      Gram matrices between runs without building d x d forms
                  stability.py  reappearance scores, one-to-one matching
                  subspace.py   Sim_F, cross-seed explained variance, effective rank
                  study.py      the seed study on top of those
                  sparsity.py   Hoyer density, product-space error, post-hoc switching off
                  evaluate.py   one autoencoder on a fixed activation set
                  sae.py        standard TopK SAE for the fair-baseline check
scripts/          extract_eval.py, extract_train.py, cache_head.py   activation sets
                  eval_recon.py, table.py, phase2_table.py          scoring and tables
                  seed_study.py, summary.py                         the seed study and its text summary
                  characterise.py, duplicates.py, ablate_sets.py    what the stable and unstable sets are
                  examples.py                                       top-activating tokens for random latents
                  posthoc.py, train_sae.py                          matched-L0 curves, fair-baseline SAEs
                  filter_eval.py, long_table.py, ablate_table.py    training-length check and summary tables
                  plots.py                                          figures from the JSON records
infra/gpu_run.sh  every GPU stage, re-runnable; infra/extra_studies*.sh are the follow-up analyses
figures/          the figures used in the write-up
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

# on a GPU machine (one 48 GB GPU, 32 GB RAM, about 150 GB disk); about 9 GPU-hours in all
bash infra/gpu_run.sh setup
bash infra/gpu_run.sh phase0      # caches, held-out set, reproduction runs
bash infra/gpu_run.sh phase1      # five seeds of each model, seed study
bash infra/gpu_run.sh phase2      # sparsity sweeps, fair-baseline SAEs, matched-L0 curves
bash infra/gpu_run.sh phase2b     # two more seeds for every phase 2 setting
bash infra/gpu_run.sh phase0b     # training-length sweep
bash infra/gpu_run.sh examples
bash infra/extra_studies2.sh && bash infra/extra_studies3.sh && bash infra/extra_studies4.sh
bash infra/gpu_run.sh long        # three seeds of each model at the paper's 2,048 steps (needs 12 GB of swap, see below)
bash infra/gpu_run.sh long0       # the other two bilinear variants at 2,048 steps

# anywhere, from the JSON records
python scripts/summary.py runs/seed_study
python scripts/phase2_table.py runs
python scripts/ablate_table.py runs/seed_study
python scripts/long_table.py runs
python scripts/plots.py runs figures
python scripts/build_page.py              # WRITEUP.md as one web page under page/
```

Run one GPU stage at a time: the dataset stream used during extraction holds 24 to 26 GB of
host memory. On a 32 GB machine add a swap file before extracting the larger cache
(`sudo fallocate -l 12G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile &&
sudo swapon /swapfile`), and remove it afterwards.
