# Predictions, written before any training run

Dated 2026-12-18. At this point the only real number seen is the pretrained autoencoder's
reconstruction error (Phase 0, step 1). No autoencoder has been trained and no seed
comparison has been computed.

## Whose predictions these are

On 2026-12-18, before the GPU instance was launched, the project owner chose to adopt the
predictions below (written by Claude) as the project's predictions rather than write a
separate set. They were written before any training run and are not edited afterwards.

## Predictions


1. TopK stable fraction at 0.7: **0.25 to 0.5**. Lower than Gerasimov et al.'s 0.62 at k = 32,
   because these runs see 8.4M tokens and their stable fraction keeps rising with tokens.
2. Bilinear stable fraction: **0.1 to 0.3 at 0.49, below 0.1 at 0.7**. Each composite latent
   mixes about 16 hidden units chosen by a mask that is fixed during training, which gives
   more ways for two seeds to end up with different latents.
3. **Less stable** than TopK at the rank-1-equivalent threshold. Moderate confidence (65%).
4. **Yes**: global Sim_F (paper's Eq. 5) above 0.8 between seeds, and cross-seed EV of the
   unstable set well above the random-latent control. Moderate confidence (70%).
5. **Above (worse)**, by a wide margin. The pretrained model's latents are dense (per-latent
   Hoyer density about 0.39), so switching all but 32 off per token should cost a lot.
   I also expect the Hoyer densities of TopK (k ≤ 128) and bilinear (α ≤ 0.8) models not to
   overlap at all, so the Hoyer-matched comparison will be between ranges, not at a point.
6. Fair-baseline check: the standard TopK SAE (bias, unit-norm decoder, Adam, best learning
   rate) lands **within 10%** of the paper's Muon TopK in vector NMSE at this token budget.
   Low confidence (55%).
7. Two runs with the same seed are **not** bit-identical (bfloat16 and compiled kernels) but
   more than 90% of latents match between them at the thresholds above.
