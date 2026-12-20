# What the code and papers actually say

Checked 2026-12-18 against the authors' repository (`tdooms/manifolds`, commit `9521b89`),
the arXiv HTML of both papers, and the Hugging Face model pages. Each item says how it was
checked. Items here correct or sharpen [PLAN.md](PLAN.md).

## Things that change what we run

1. **Which base model.** The paper (App. B) says `Qwen3.5-0.8B-Base`. The code default
   (`src/cli/conf/train.yaml`) is `Qwen/Qwen3.5-0.8B`, and the pretrained weights live in
   `tdooms/qwen3.5-0.8b-scope`, a name the code derives from the model name, which would be
   `qwen3.5-0.8b-base-scope` for the Base model. Both models exist on Hugging Face.
   **Resolved 2026-12-18:** the pretrained autoencoder scores 0.363 on held-out tokens from
   `Qwen/Qwen3.5-0.8B` and 0.437 on the same documents through `Qwen/Qwen3.5-0.8B-Base`
   (15,624 tokens each, standard error 0.001; see RESULTS.md). It was trained on the
   non-Base model, which is also the code default. We use `Qwen/Qwen3.5-0.8B` throughout.
   Which model produced the paper's Fig. 4 cannot be told from here; worth asking Ward.

2. **The pretrained model is not the paper's default configuration.** README: it was trained
   for 8,192 steps at batch 64 (about 134M tokens by that description; the paper's App. H
   says "≈64M tokens, 8× longer than for Figure 4"). The default is 1,024 steps at batch 32
   (8.4M tokens). So a default retrain is expected to have *higher* error than 0.352, and
   "retrain within a few percent of the pretrained one" (plan, Phase 0 step 2) is not the
   right check. The right check for a default retrain is the layer-18 composite bar in
   Fig. 4, which has to be read off the figure (no number in the text).

3. **Token count.** Paper Fig. 7 lists "Steps 2¹¹" and "Total tokens ≈8M"; the code default
   is 1,024 steps, and 1,024 × 32 × 256 = 8,388,608. The README also says each cache holds
   "1024 × 32 × 256 ≈ 8 M tokens". We use 1,024 steps (8.39M tokens before dropping BOS and
   padding) and treat 2¹¹ as a typo. Tokens actually seen are logged per run.

4. **Seed handling.** `cfg.seed` sets both the autoencoder init (`torch.manual_seed`) and
   the data stream shuffle. When training from a saved activation cache the data order is
   fixed by the cache (shards read in sorted order), so changing `seed` changes the init
   only. That is what the seed study needs: one cache, five seeds. The save folder name
   does not include the seed, so each seed needs its own `autoencoder.tags`.

5. **The paper's reported errors are on training tokens.** `figures/pareto.py` and
   `figures/layers.py` evaluate on the first batch(es) of the same cache used for training
   (8,192 tokens for the Pareto figure). Each token is seen once in training, so this is
   mild, but our numbers come from a separate held-out set and may differ slightly.

6. **The TopK baseline is weaker than a standard TopK SAE.** `autoencoders/topk.py`: no
   encoder or decoder bias, no decoder norm constraint, no auxiliary loss for dead latents,
   top-k taken over raw pre-activations (no ReLU), Muon optimiser. The plan's fairness check
   (one TopK with Adam) should also cover a decoder bias and unit-norm decoder, since those
   are standard (Gao et al. 2024) and Gerasimov et al. use unit-norm decoders plus the
   dead-latent loss. Otherwise the SAE side of the comparison is not the SAE of the
   literature.

7. **Sign of a bilinear latent is a gauge freedom.** The decoder is tied
   (X̂ = Σ z_i W_i), so W_i → −W_i flips z_i and leaves the reconstruction unchanged; the
   offset flips with it. Matching across seeds therefore uses |cosine| for bilinear latents.
   For the SAE the sign is not free (top-k keeps the largest pre-activations), so raw cosine
   is used there, as in Gerasimov et al.

8. **Offset sign.** The loss uses `density(latent + offset)`; the paper writes z_i − b_i. So
   b_i = −offset_i, and the "off" value used by the post-hoc threshold is −offset_i.

## Things worth reporting to the authors

9. **Paper Eq. 5 and the code compute different numbers.** Eq. 5:
   Sim_F = 2 Tr(K K′) / (‖K‖² + ‖K′‖²), which in terms of the cross Gram F is
   2‖F_ab‖²_F / (‖F_aa‖²_F + ‖F_bb‖²_F). `analysis/similarity.py::pairwise` computes
   2‖F_ab‖_F / (‖F_aa‖_F + ‖F_bb‖_F), without the squares. For equal self-norms the code's
   value is the square root of the paper's, so it reads higher (0.81 by Eq. 5 shows as 0.90).
   Verified on a tiny case against the explicit d²×d² operator
   (`tests/test_metrics.py::test_sim_f_against_explicit_operator`). We report both.

10. **The training loss includes the antisymmetric part of the reconstruction.** The loss
    uses K = C[(LLᵀ)⊙(RRᵀ)]Cᵀ, the Gram of the unsymmetrised forms l_j r_jᵀ. The target xxᵀ is
    symmetric, so the antisymmetric part of X̂ is pure error:
    ‖X̂ − X‖² = ‖sym(X̂) − X‖² + ‖antisym(X̂)‖². Symmetrising the decoder after training can
    only lower the reported error. On the pretrained model the gap is small: 0.6% of the
    error (0.3634 as trained, 0.3612 symmetrised). We report both.

11. **Their similarity code does symmetrise** (answering the plan's question): `network()`
    contracts the polarised form ¼[(l+r)(l+r)ᵀ − (l−r)(l−r)ᵀ] = ½(l rᵀ + r lᵀ). Our Gram
    shortcut reproduces `analysis.similarity.cross` to 1e-9 on a tiny model
    (`tests/test_forms.py::test_matches_authors_tensor_network`). Their contraction runs in
    bfloat16 for the paper figure; ours runs in float32 or float64.

12. **Product-space conversion.** Eq. 9 is exact per token. `figures/layers.py` applies it to
    the batch means of s and n, which is not the same as the mean of the per-token values.
    We apply it per token.

13. **Fig. 4 targets for the default-length retrain (layer 18).** Read from the bar
    geometry of the figure's vector graphics in the arXiv HTML (not by eye): quadratic
    0.3301, composite 0.3809, atomic 0.3965, TopK raw (vector space) 0.1748, TopK corrected
    (product space) 0.3194. The values are quantised to about 0.002 because the authors
    evaluate in bfloat16. These are on training tokens (item 5) with the batch-mean
    conversion (item 12). Composite at 0.38 against the pretrained model's 0.352 fits
    item 2 (8x longer training).

14. **A different stream seed does not give held-out text.** The held-out set uses stream
    seed 1234 against the cache's seed 0, but both shuffle the same first buffer of the
    dataset stream. On the GPU run, 1,564 of the 2,588 candidate sequences were identical
    to training-cache sequences and were dropped by the row-hash exclusion; the 1,024 kept
    sequences (250,367 tokens) have no row in common with the cache. Without the exclusion
    step about 60% of the "held-out" set would have been training text.

15. **`penalty` is in the config but not in the loss.** `Config.penalty = 0.1`
    (`src/autoencoders/base.py:58`) is read by no training code at the pinned commit (only a weight-migration script copies it): `loss_fn` is
    reconstruction error plus the Hoyer term, and `train.yaml` has no such key. The README
    says the paper runs used "default `penalty=0.1`" and calls the released model's run
    "with the closed-form decorrelation penalty". So the authors' runs may have had a loss
    term that models retrained from the released code lack. Found on 2026-12-19, after
    all runs; not tested.

## Metric definitions taken from Gerasimov et al. (verified in the HTML)

- Match: cos(decoder_i^(A), decoder_j^(B)) ≥ θ, θ = 0.7, following Leask et al. (2025); no
  separate calibration. Many-to-one (max over the other run). One-to-one Hungarian only as
  a check (IoU 0.978 ± 0.001).
- p̂_i = (1/N) Σ_k 1{max_j cos ≥ θ}, N = 95 other seeds; stable p̂ ≥ 1 − ε, unstable p̂ ≤ ε,
  ε = 0.05 (also 0.01). With our N = 4, stable means "in all four", unstable "in none".
- Seeds differ in SAE init only; same activation order.
- Cross-seed EV (App. F.1): EV^(a→s)(r) = ‖P_a(r) X_s‖²_F / ‖X_s‖²_F, with X the matrix of
  unit-norm decoder vectors of the stable (or unstable) set and P_a(r) the projector on
  seed a's top-r singular directions. Set effective rank: exp of the entropy of normalised
  singular values, size-matched over 50 random subsamples.
- Their headline for TopK (GPT-2 layer 7, 16k latents): k=32 → 0.619 stable, 0.053
  unstable; k=64 → 0.522 stable, 0.098 unstable.
- Random-model control: on a randomly initialised GPT-2 the stable fraction collapses.
- The paper gives no random-subspace baseline for cross-seed EV on real models. For a
  random r-dimensional subspace of a D-dimensional space the expected EV is r/D
  (D = d for SAE directions, d(d+1)/2 for symmetric forms); we add it.

## A principled starting point for the bilinear threshold

For a rank-1 form w wᵀ the Frobenius cosine between two forms is the square of the cosine
between their vectors. So θ = 0.7 on SAE decoder directions corresponds to 0.49 on rank-1
forms. We report bilinear results at 0.49 and 0.7, the full θ sweep, and thresholds
calibrated on untrained autoencoders.
