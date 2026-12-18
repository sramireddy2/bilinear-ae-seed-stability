# Results so far

Updated 2026-12-18. Only Phase 0, step 1 has been run. No autoencoder has been trained yet,
and nothing below bears on the two research questions.

## Phase 0, step 1: the pretrained autoencoder on held-out tokens

Pretrained composite autoencoder `tdooms/qwen3.5-0.8b-scope/composite-l18-x16-b8-h3e-1`
(revision `00687d2`), scored on 15,624 tokens from 64 FineWeb-Edu documents drawn with a
different stream seed (1234) from training (0). Activations were extracted on this laptop's
CPU in float32; the authors extract in bfloat16 on GPU. Records: `runs/phase0/*.json`.

| Activations from | Product-space NMSE | s.e. | With symmetrised decoder | Hoyer density per latent |
| --- | --- | --- | --- | --- |
| `Qwen/Qwen3.5-0.8B` | 0.3634 | 0.0010 | 0.3612 | 0.386 |
| `Qwen/Qwen3.5-0.8B-Base` | 0.4371 | 0.0010 | 0.4349 | 0.398 |

The repository README lists 0.352 for this model.

What this shows:

- The pipeline reproduces the published number to within about 3% (0.363 against 0.352).
  The remaining gap is not explained yet. Candidates: our tokens are held out while the
  README number was probably measured on training-cache tokens; float32 against bfloat16
  activations; 64 documents is a small sample of documents even though the per-token
  standard error is small (tokens within a document are correlated, so 0.001 understates
  the uncertainty). The GPU run scores the same model on training-cache tokens in bfloat16
  as well, which separates these.
- The pretrained autoencoder belongs to `Qwen/Qwen3.5-0.8B`, not the `-Base` model the
  paper's appendix names.
- Symmetrising the decoder lowers the error by 0.6%. The antisymmetric part of the
  reconstruction is real but small.
- No dead latents. Per-latent Hoyer density has median 0.38 and 95th percentile 0.64.

Not checked on the laptop: the authors' own `reconstruction` method on the full-size model
(it needs too much memory on CPU). Our error formula matches it to 1e-9 on a small model
(`tests/test_evaluate.py`), and the GPU run repeats the comparison at full size.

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
