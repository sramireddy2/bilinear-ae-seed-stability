# Project plan: are bilinear autoencoder latents reproducible, and how do they compare to SAEs at matched sparsity?

Saved 2026-12-18 from the plan as pasted into the session. Corrections found while
reading the code and papers are in [NOTES.md](NOTES.md), not edited in here.

Builds on: Dooms & Gauderis et al., "Bilinear autoencoders find interpretable manifolds"
([arXiv 2605.08891](https://arxiv.org/abs/2605.08891)) and Gerasimov et al., "Unstable
Features, Reproducible Subspaces" ([arXiv 2606.12138](https://arxiv.org/abs/2606.12138)),
which Ward pointed to.

## 1. The two gaps

| Gap | What the paper did | What this project does |
| --- | --- | --- |
| Reproducibility | Compared runs that differ in the sparsity weight α, not the random seed. Result: individual latents agree 15–50%, the global subspace >90%. | A seed-only study, like Gerasimov et al. ran for SAEs: same data, same order, same hyperparameters, different init. Are bilinear latents more or less reproducible than SAE latents? Do the unstable ones also form reproducible subspaces? |
| Sparsity-matched comparison | Compared to a single TopK SAE on reconstruction only. Quadratic latents have no L0, so there is no fair Pareto curve. | Ward's two suggestions: (a) Hoyer sparsity computed identically on both model types, and (b) a post-hoc threshold on bilinear latents to get an L0, then NMSE-vs-L0 curves against TopK at several k. |

One-line pitch to Ward when results are sent: "Bilinear latents are [more/less/equally]
seed-stable than TopK SAE latents at matched sparsity, and their unstable latents
[do/don't] concentrate in reproducible subspaces."

Write predictions down before running anything (a 5-line note with a date).

## 2. Setup (reuse the authors' code)

- Code: github.com/tdooms/manifolds (MIT). The link printed in the paper, tdooms/bae, is dead.
- Pretrained weights: Hugging Face `tdooms/qwen3.5-0.8b-scope`, folder `composite-l18-x16-b8-h3e-1`.
- Model and site: Qwen3.5-0.8B-Base, layer 18, hook `mlp` (the input to the MLP block, i.e.
  the normed post-attention residual). Same hook for the SAEs. Print the hook's tensor once
  and confirm what it is.
- Size: k = 8,192 latents, h = 16,384, batch 32×256, Muon, lr 0.03, α = 0.3. FineWeb-Edu sample-10BT.
- Compute: about 15 min per autoencoder on an RTX 4080; full plan roughly 15–25 runs, 6–10 GPU-hours.

## 3. Phase 0: reproduce before extending (days 1–4)

1. Load the pretrained composite AE and compute NMSE on held-out tokens (README lists MSE ≈ 0.352).
2. Retrain one composite AE from scratch with the default config; NMSE within a few percent.
3. Train the TopK baseline (k = 32) and check the Fig. 4 ordering at layer 18:
   quadratic < composite < atomic, bilinear at or below TopK in product-space error.
4. Log the actual token count (2¹¹ steps × 32 × 256 ≈ 16.8M vs "≈8M" in the text vs code default 1,024 steps ≈ 8.4M). Pick one, record it, use it everywhere.

If any step is off by a lot, stop and debug.

## 4. Phase 1: seed reproducibility (week 2)

**Runs.** 5 seeds × composite bilinear AE and 5 seeds × TopK SAE (k = 32, 8,192 latents).
Everything identical except the init seed. Optional: 2 more runs per model where only the
data order changes.

**Comparing latents across seeds.** SAE: cosine between unit-normed decoder columns.
Bilinear: each latent is W_i = Σ_j C_ij l_j r_jᵀ; only the symmetric part matters.
All pairwise Frobenius inner products without building d×d matrices:

- G = C · [(L L′ᵀ) ⊙ (R R′ᵀ)] · C′ᵀ  (⟨W_i, W′_m⟩)
- G_T = C · [(L R′ᵀ) ⊙ (R L′ᵀ)] · C′ᵀ  (⟨W_i, W′_mᵀ⟩)
- G_sym = ½(G + G_T), normalised by each run's own self-similarity diagonal.

Check against the repo's `similarity.py`; report whether it symmetrises.

**Metrics (mirror Gerasimov et al.).**

- Latent-level stability: p̂ = fraction of the other seeds containing a match with cosine ≥ θ.
  Fraction stable (p̂ ≥ 0.95) and unstable (p̂ ≤ 0.05). Also one-to-one Hungarian matching.
- θ needs calibration: 0.7 was for SAE decoders in ℝ^d. Sweep θ from 0.3 to 0.9, calibrate
  each model's θ against its null distribution.
- Subspace-level: the paper's Sim_F (Eq. 5) across seed pairs; Gerasimov's cross-seed
  EV^{(a→s)}(r), separately for stable and unstable sets.
- Characterise unstable latents: firing frequency, effective rank of W_i.

**Null baselines.** Untrained AEs (2–3 random inits); random-model control (2 seeds on a
randomly initialised Qwen); random subspace of the same dimension.

## 5. Phase 2: sparsity-matched comparison (week 3)

**(a) Hoyer, identical on both.** Per-latent Hoyer density across tokens with offset b_i
(b_i = 0 for TopK); also the per-token version across latents. NMSE vs mean Hoyer density:
α ∈ {0.1, 0.2, 0.3, 0.5, 0.8} for bilinear, k ∈ {16, 32, 64, 128} for TopK.

**(b) Post-hoc threshold for an L0.** z̃_i = z_i if |z_i − b_i| > τ·σ_i else b_i. L0 = number
of latents that deviate from b_i. Sweep τ; overlay TopK points. Both models in product-space
error (App. F conversion for TopK).

**Fairness checks.** Same tokens, hook, latent count, token budget. One TopK trained with
plain Adam. Dead and dense latents reported for every model.

## 6. Stretch goals

- Downstream CE/KL with the AE spliced in (needs an oracle sign; flag the caveat).
- Do pooled-across-seeds bilinear latents interpret better?

## 7. Accuracy checklist

- Unit-test the math on tiny sizes (d = 8, h = 16, k = 4) against explicit d×d computation, to 1e-5.
- Fixed held-out token set from a different shard than training, the same for every model.
- At least 3, ideally 5 seeds; mean ± std or bootstrap 95% CIs.
- Every metric next to its null baseline.
- Sweep θ, ε, τ; show curves.
- Run log: commit hash, config, seed, token count, metrics as JSON per run.
- Look at examples: top activating tokens for 10 stable and 10 unstable latents.
- 1-hour post-mortem at the end of each week.

## 8. Timeline and deliverable

| Week | Goal | Done when |
| --- | --- | --- |
| 1 | Phase 0 reproduction + unit tests | Pretrained and retrained NMSE match the paper; tests pass |
| 2 | Phase 1 seed study | Stability curves, subspace EV and null baselines for both models |
| 3 | Phase 2 sparsity-matched Pareto | NMSE vs Hoyer and NMSE vs L0 plots, fairness checks done |
| 4 | Write-up | 2–3 page doc or LessWrong draft: 4–5 plots, takeaway, limitations, code link |

Send Ward: the one-paragraph takeaway, the 3–4 key plots, and the repo link.
