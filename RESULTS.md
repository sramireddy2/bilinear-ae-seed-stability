# Results so far

Updated 2026-12-19. Phase 0 (reproduction) is complete. Phase 1 (seed study) is running.
Nothing below bears on the two research questions yet.

## Phase 0: reproduction of the paper's numbers

Setup: `Qwen/Qwen3.5-0.8B`, layer 18, input of the MLP block; training cache of 9,997,352
tokens extracted with the authors' command; each run trained with the authors' trainer at
its defaults (1,024 steps of 8,192 tokens, seed 0). One L40S GPU. Records with commit
hashes and configs: `runs/phase0/`.

Two evaluation sets:

- **cache head**: the first 65,536 tokens of the training cache, in float32. This is the
  kind of token the paper's Fig. 4 is measured on (training tokens).
- **held-out**: 250,367 tokens from 1,024 sequences that share no token row with the
  training cache (see NOTES.md item 14).

| Model | Paper | Ours, cache head | Ours, held-out |
| --- | --- | --- | --- |
| Pretrained composite (authors' weights; 8x to 16x more training tokens: Appendix H says 64M, the README's settings give 134M) | 0.352 (README) | 0.3572 | 0.3535 |
| TopK SAE k=32, vector-space NMSE | 0.1748 (Fig. 4) | 0.1753 | 0.1742 |
| TopK SAE k=32, product-space NMSE | 0.3194 (Fig. 4) | 0.3188 | 0.3171 |
| Quadratic (dense C), retrained | 0.3301 (Fig. 4) | 0.3450 | 0.3418 |
| Composite (0.1% of C kept), retrained | 0.3809 (Fig. 4) | 0.4069 | 0.4031 |
| Atomic (no C), retrained, 8,192 latents | 0.3965 (Fig. 4) | 0.4320 | 0.4283 |

Standard errors over tokens are 0.0005 or less on the cache head and 0.0002 on the held-out
set. The Fig. 4 values are read from the figure's vector graphics (bar heights), not by eye;
they are quantised to about 0.002 because the authors evaluate in bfloat16.

What reproduces:

- The pretrained model: 0.3535 held-out and 0.3572 on training tokens against 0.352. The
  3% gap seen on the laptop (0.363 on 15,624 tokens from 64 documents) was the small
  document sample; with 1,024 sequences the number is within 0.5% of the README.
- The TopK baseline, to three decimals in both vector space and product space.
- The ordering quadratic < composite < atomic.
- No train/held-out gap: every model scores slightly better on held-out tokens than on the
  cache head, so the paper's use of training tokens does not flatter its numbers.

What does not reproduce:

- The three retrained bilinear models are 4.5% (quadratic), 6.8% (composite) and 9.0%
  (atomic) above the Fig. 4 bars. This is not seed noise: five composite seeds give
  0.4067 ± 0.0007 on training tokens (range 0.4061 to 0.4078) against 0.3809.
- The gap is not an evaluation artefact on our side: the error formula agrees with an
  explicit d x d reconstruction and with the authors' own `reconstruction` method to 2e-15
  in float64 at full size (`runs/phase0/crosscheck_explicit_pretrained.json`), the final
  training-log values (bfloat16, authors' code) are 0.402 to 0.404 for the composite run,
  and the same pipeline matches the pretrained model and TopK.
- Ruled out: half precision and `canonicalize()`. Scoring the same weights the way the
  authors' figure script does (first cache batches, bfloat16, after `canonicalize()`)
  changes the composite number from 0.4077 to 0.4072 and the others by less than 0.001
  (`runs/phase0/authors_protocol.json`). The gap is in the trained weights.
- Most likely cause, supported but not confirmed: the paper's runs saw more training tokens
  than the released defaults give. Appendix B lists 2^11 steps; the README and config
  train 2^10, and the batch size was halved in the repository on 2026-04-29. A
  training-length sweep of the composite model (`runs/phase0b/`, one seed each, training
  tokens / held-out):

  | steps | 512 | 768 | 1,024 (default) | 1,216 | paper Fig. 4 |
  | --- | --- | --- | --- | --- | --- |
  | product-space NMSE | 0.4621 / 0.4582 | 0.4215 / 0.4176 | 0.4069 / 0.4031 | 0.3981 / 0.3944 | 0.3809 |

  The error is still falling by about 0.035 per doubling at the default length, so twice
  the tokens would give roughly 0.37, and the paper's 0.381 sits between the 1,024-step
  and the extrapolated 2,048-step values. A 2,048-step run was not done: it needs a
  training cache of 16.8M tokens and ours has 10.0M (1,216 steps is the most it supports).
- The atomic bar may also be a different model size: the released figure script loads the
  atomic model with 16,384 latents, the README command trains 8,192. At 16,384 latents and
  1,024 steps we get 0.3718 (training tokens), at 8,192 latents 0.4320; the paper's 0.3965
  lies between.
- The released figure script cannot read the released cache format (it requests batches of
  8,192 sequences, which yields nothing), so the code that made Fig. 4 is not the code at
  the pinned commit.

Decision: the gate is treated as passed. The data, hook, model and error computation are
verified by the pretrained and TopK rows, which is what the seed study depends on. The
bilinear retraining gap is carried as an open item and reported in the write-up.

Other observations from these runs:

- TopK: 629 of 8,192 latents never fire on the cache head (514 on held-out); per-token L0 is
  exactly 32; reconstruction norm ratio 0.81.
- Bilinear models: no dead latents. Hoyer density per latent 0.31 (composite), 0.32
  (atomic), 0.39 (quadratic), against 0.04 for TopK. The ranges do not overlap, as the plan
  anticipated; the post-hoc L0 comparison is needed.
- The antisymmetric part of the reconstruction accounts for 0.4% to 1.9% of the error.
- The base model is `Qwen/Qwen3.5-0.8B`: the pretrained autoencoder scores 0.437 on
  `-Base` activations (laptop measurement).
- The random-weights model's activations at this hook all have norm exactly 32 (the hook
  sits after a normalisation layer), against 42.3 +- 1.0 for the trained model.

## Checks on the method (no real data involved)

49 unit and fabricated-data tests pass (`python -m pytest tests -q`), including:

- the Gram shortcut against explicit d×d forms, dense and sparse C, to 1e-9;
- agreement with the authors' tensor-network similarity code;
- a run whose forms are transposed (same latents, different antisymmetric part) is a perfect
  match under the symmetric cosine and not under the plain one;
- cross-seed explained variance against an explicit SVD projection, and its chance level r/D;
- on fabricated runs with 20 shared latents plus 30 latents redrawn inside one shared
  15-dimensional subspace, the pipeline labels the shared ones stable, the redrawn ones
  unstable, and gives the unstable set a cross-run explained variance of 1.0 at rank 15,
  against 0.05 by chance; with no shared subspace it returns the chance level.
