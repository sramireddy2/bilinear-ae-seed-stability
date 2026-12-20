# Seed stability and sparsity-matched comparison of bilinear autoencoders

Extends Dooms, Gauderis et al., "Bilinear autoencoders find interpretable manifolds"
(arXiv 2605.08891) with two measurements the paper does not report:

1. **Seed reproducibility.** Train the composite bilinear autoencoder and a TopK SAE with
   five init seeds each (same data, same order) and measure, as Gerasimov et al.
   (arXiv 2606.12138) did for SAEs, which latents reappear across seeds and whether the ones
   that do not still span a reproducible subspace.
2. **Sparsity-matched comparison.** Hoyer density computed the same way on both model types,
   and an L0 obtained by switching bilinear latents off after training.

## Findings

One model (Qwen3.5-0.8B, layer 18 MLP input), 8,192 latents, five seeds per autoencoder
at the released default training length (1,024 steps) and three seeds at 2,048 steps.
Errors are product-space NMSE on held-out tokens. Details, nulls and figures are in
[WRITEUP.md](WRITEUP.md).

- **Stable fractions are similar at the default length, and the SAE is ahead with more
  training.** At cosine 0.7, 31% of bilinear latents and 34% of TopK SAE latents are found
  in all four other seeds (0% for untrained autoencoders). At 2,048 steps, counting latents
  found in both other seeds, it is 40% against 58%.
- **The two models reproduce different things.** In the SAE the stable latents do the
  reconstruction. In the bilinear model they are small, sparse latents: kept alone they give
  an error of 0.88 to 0.94 (full model 0.38 to 0.41), while the 40% of latents found in no
  other seed carry most of the reconstruction.
- **Many bilinear latents are near-copies.** 30% of latents have a near-copy in the same
  model at the default length and 22% at 2,048 steps (TopK: 0%). Of the stable latents,
  61% have one at the default length and 40% at 2,048 steps.
- **The unstable bilinear latents share part of their subspace.** Another seed's unstable
  set captures about 53% of the way from a random-latent baseline to the same-seed ceiling.
- **At matched sparsity the bilinear model is far behind.** With 32 latents switched on per
  token after training, its error is 0.79 against 0.32 for the SAE. Hoyer density cannot
  match the two either: the ranges do not overlap.
- **A high global similarity score is not evidence of learned features on its own.**
  Autoencoders trained on a randomly initialised model, which reconstruct nothing, score
  0.81; real seeds score 0.83.

Two open points, both questions for the paper's authors:

- The paper's TopK number reproduces at its stated training length. Its composite number is
  matched here only at twice that length, for a reason not identified.
- The authors' README mentions a decorrelation penalty that the released training code does
  not apply, so the bilinear models retrained here lack it. If it matters, the near-copy,
  stability and ablation results could change.

## Documents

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
bash infra/gpu_run.sh long        # three seeds of each model at 2,048 steps (needs 12 GB of swap, see below)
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

## License

MIT, see [LICENSE](LICENSE). It covers the code and documents in this repository. The
authors' code (`third_party/manifolds`, fetched separately and not included here) is under
its own MIT license. The text excerpts under `runs/examples/` come from the FineWeb-Edu
dataset and keep that dataset's terms.
