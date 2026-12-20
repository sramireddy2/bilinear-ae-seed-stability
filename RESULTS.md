# Results

Updated 2026-12-19. All phases are complete. Every number below comes from a JSON record
under `runs/` that carries the commit hash, configuration and seed; the short version with
figures is in `WRITEUP.md`.

Contents: Phase 0 (reproduction), Phase 1 (seed reproducibility at the default training
length), the same at 2,048 steps, Phase 2 (sparsity-matched comparison),
predictions scored, checks on the method.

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

What does not reproduce at the released default length:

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
- **The composite number is matched at 2,048 steps; why is not known.** Appendix B's table
  lists 2^11 steps but also about 8M tokens in total, which is 2^10 steps at its batch size;
  the README gives `steps=1024` for all the paper's runs, and Appendix H says the 64M-token
  viewer model was trained 8x longer than Fig. 4. So the paper's stated length is 1,024
  steps, and longer training is one way to close the gap here, not a demonstrated cause.
  Untested candidates: a decorrelation penalty that the README mentions and the released
  code does not apply (see "A possibly missing loss term" below), and the batch size, which
  was halved in the repository on 2026-04-29. A training-length sweep of the composite model (`runs/phase0b/`, one seed
  each up to 1,216 steps; `runs/long/`, three seeds at 2,048 steps on a larger cache;
  training tokens / held-out):

  | steps | 512 | 768 | 1,024 (default) | 1,216 | 2,048 | paper Fig. 4 |
  | --- | --- | --- | --- | --- | --- | --- |
  | product-space NMSE | 0.4621 / 0.4582 | 0.4215 / 0.4176 | 0.4069 / 0.4031 | 0.3981 / 0.3944 | 0.3815 ± 0.0008 / 0.3779 ± 0.0008 | 0.3809 |

- The other models at 2,048 steps (training tokens; one seed for the bilinear variants,
  three for TopK):

  | Model | Paper | 1,024 steps | 2,048 steps |
  | --- | --- | --- | --- |
  | Composite | 0.3809 | 0.4067 ± 0.0007 (5 seeds) | 0.3815 ± 0.0008 (3 seeds) |
  | Quadratic (dense C) | 0.3301 | 0.3450 | 0.3368 |
  | Atomic, 8,192 latents | 0.3965 | 0.4320 | 0.4292 |
  | TopK k = 32, product space | 0.3194 | 0.3188 | 0.2937 ± 0.0004 |
  | TopK k = 32, vector space | 0.1748 | 0.1753 | 0.1598 ± 0.0002 |

  The quadratic model comes within 2% of its bar. The atomic model does not move with
  training length, so its gap has another cause, possibly size: the released figure script
  loads the atomic model with 16,384 latents, the README command trains 8,192. At 16,384
  latents and 1,024 steps we get 0.3718, at 8,192 latents 0.4320; the paper's 0.3965 lies
  between.
- **My TopK run matches the paper at 1,024 steps; my composite runs match only at 2,048.**
  At 2,048 steps the TopK SAE scores 0.2937 in product space. Nothing in the paper or the
  README suggests the two models in Fig. 4 were trained for different lengths, so this is
  a discrepancy in my reproduction of the composite model, cause unknown. A question for
  the authors: which training length and which loss produced the composite bar.
- **A possibly missing loss term.** The README's "Paper experiments" section says the runs
  used "default `penalty=0.1` ... from the yaml" and describes the long run behind the
  released model as "with the closed-form decorrelation penalty"
  (`autoencoder.penalty=0.1`). The released model's config carries `penalty: 0.1`, but so
  does every model retrained here, because it is the default, so the field is no evidence
  either way. At the
  pinned commit `penalty` is a field of the config class (`src/autoencoders/base.py`,
  line 58) that no training code reads: `loss_fn` returns reconstruction error plus the Hoyer term and never reads it,
  `train.yaml` has no such key, and the paper does not mention it. Every bilinear model
  retrained here was therefore trained without a decorrelation term. Whether the authors'
  runs had one active is unconfirmed; the README's wording is the only evidence. If they did, it is
  an alternative explanation for the near-copy latents (Phase 1 section 2) and possibly
  for the composite gap at 1,024 steps, and the stability and ablation results for the
  bilinear model could differ under a faithful retraining.
- The released figure script cannot read the released cache format (it requests batches of
  8,192 sequences, which yields nothing), so the code that made Fig. 4 is not the code at
  the pinned commit.

Decision at the time: the gate was treated as passed. The data, hook, model and error
computation are verified by the pretrained and TopK rows, which is what the seed study
depends on. The composite gap was carried as an open item. The 2,048-step runs above match
the paper's number but do not explain the gap, so it stays open.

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

## Phase 1: are the latents reproducible across seeds?

Setup: five seeds (0 to 4) of the composite bilinear autoencoder (16,384 hidden units,
8,192 latents, Hoyer weight 0.3, 0.1% of the mixing matrix kept) and five of the TopK SAE
(k = 32, 8,192 latents), each trained with the authors' trainer at its defaults on the
same cache (1,024 steps of 8,192 tokens). The seed changes the initialisation only; the
data order is fixed by the cache. Held-out product-space NMSE: 0.4029 ± 0.0007 (bilinear),
0.3168 ± 0.0005 (TopK). Records: `runs/seed_study/`.

Definitions follow Gerasimov et al. A latent of one seed "reappears" in another seed if its
largest cosine with any latent there is at least θ. With four other seeds, a latent is
**stable** if it reappears in all four and **unstable** if in none. Bilinear latents are
compared as symmetric forms with |cosine| (a form's sign is arbitrary); SAE latents as
decoder directions. ± is the standard deviation over the five anchor seeds, which share
runs and so are not independent.

### 1. Stable and unstable fractions

| θ | Bilinear stable | Bilinear unstable | TopK stable | TopK unstable |
| --- | --- | --- | --- | --- |
| 0.3 | 0.809 ± 0.002 | 0.045 ± 0.003 | 0.808 ± 0.002 | 0.172 ± 0.002 |
| 0.4 | 0.661 ± 0.003 | 0.134 ± 0.003 | 0.733 ± 0.005 | 0.192 ± 0.003 |
| 0.49 | 0.555 ± 0.007 | 0.213 ± 0.005 | 0.618 ± 0.005 | 0.233 ± 0.004 |
| 0.6 | 0.438 ± 0.007 | 0.309 ± 0.005 | 0.465 ± 0.003 | 0.309 ± 0.003 |
| 0.7 | 0.310 ± 0.001 | 0.399 ± 0.007 | 0.339 ± 0.003 | 0.395 ± 0.001 |
| 0.8 | 0.180 ± 0.005 | 0.523 ± 0.005 | 0.234 ± 0.003 | 0.495 ± 0.003 |
| 0.9 | 0.057 ± 0.006 | 0.717 ± 0.007 | 0.134 ± 0.002 | 0.640 ± 0.003 |

Baselines for these numbers:

| Baseline | Bilinear, stable at 0.7 | TopK, stable at 0.7 |
| --- | --- | --- |
| Untrained autoencoders (fresh initialisations, same architecture) | 0.000 at every θ ≥ 0.3; largest best-match cosine 0.009 | 0.000 at every θ ≥ 0.3; largest best-match cosine 0.186 |
| Same seed trained twice | 1.000 (every latent matches at cosine 1.000) | 1.000 |
| Autoencoders trained on a randomly initialised Qwen (2 seeds) | **0.977** | 0.005 |

Which threshold to compare at is a judgement call. Two forms built from vectors that match
at cosine 0.7 match at 0.49, so 0.49 for forms corresponds to 0.7 for directions if the
forms are close to rank one. Read at equal thresholds, the two models are close (0.31 vs
0.34 at 0.7). Read at the rank-one-equivalent pair, the bilinear model is higher (0.56 at
0.49 vs 0.34 at 0.7). Both readings are qualified by sections 2 to 4.

TopK among latents that fire at least once on the held-out set: 0.361 stable and 0.357
unstable at 0.7 (15% of the unstable set never fires).

### 2. A third of the bilinear latents are near-copies of another latent in the same run

| | Bilinear (5 seeds) | TopK (5 seeds) | Authors' pretrained bilinear | Dense-C bilinear (1 seed) |
| --- | --- | --- | --- | --- |
| Latents with another latent of the same run at \|cosine\| ≥ 0.9 | 30.5% | 0.0% | 1.5% | 1.5% |
| at ≥ 0.95 | 25.0% | 0.0% | 1.1% | 0.0% |
| Distinct latents after merging at 0.9 | 75.8% | 100% | 99.2% | 98.9% |
| Hidden units that no latent reads | 7,276 to 7,505 of 16,384 | n/a | 367 of 16,384 | 0 |

- 98% of the near-copies read the same top hidden unit as their copy (22% for other
  latents), and that unit supplies a median 83% of the summed contributions to the latent's form. Half of the copy pairs
  have opposite sign. The copies are several latents reading one hidden unit.
- The copies recede with training, slowly: 22% of latents at 2,048 steps (next section),
  and almost none in the authors' released model. That model differs from these runs in
  two ways that cannot be separated here: 8x to 16x more tokens than the default, and
  possibly a decorrelation penalty that the released code does not apply (Phase 0, "A
  possibly missing loss term"), which would act directly against copies. The copies are
  not a property of the architecture as such; whether they come from short training, the
  missing penalty or both is open.
- Stable bilinear latents are mostly these copies: at θ = 0.7, 61% ± 1% of stable latents
  have a near-copy (≥ 0.9) in their own run against 5% of unstable ones (50% against 1% at
  θ = 0.49). The median stable latent has a within-run nearest neighbour at cosine 0.95,
  the median unstable one at 0.15.

Counting each distinct latent once changes the bilinear numbers and not the TopK ones:

| Counting rule | Bilinear stable, θ = 0.49 | θ = 0.7 | TopK stable, θ = 0.49 | θ = 0.7 |
| --- | --- | --- | --- | --- |
| Any match counts (Gerasimov et al.) | 0.555 | 0.310 | 0.618 | 0.339 |
| Near-copies (≥ 0.9) merged first | 0.434 | 0.197 | 0.618 | 0.339 |
| Near-copies (≥ 0.8) merged first | 0.389 | 0.166 | 0.618 | 0.339 |
| Optimal one-to-one matching (Hungarian) | 0.341 | 0.166 | 0.466 | 0.294 |
| Mutual best match only | 0.177 | 0.102 | 0.389 | 0.309 |

### 3. The random-weights control: a collapsed dictionary scores as fully stable

Bilinear autoencoders trained on activations of a randomly initialised Qwen reconstruct
nothing (product NMSE 0.9997 and 1.0003), yet 98% of their latents are "stable" at 0.7, and
95% under one-to-one matching. The cause is collapse: 99.4% of latents have a near-copy,
and the 8,192 latents fall into 50 and 76 groups (one group holds 5,393 and 7,698 latents).
The few collapsed forms are the same in both seeds. They are not the identity form
(|cosine| with it 0.03); what they are was not investigated. TopK SAEs on the same
activations show no stability (0.005) and no duplicates.

So a high stable fraction does not by itself show that learned features reproduce. It has
to be read with the duplicate count and the reconstruction error. For the trained-model
bilinear runs neither alarm is at the collapsed level (76% distinct, NMSE 0.40), but the
duplicate share is far from zero.

A high global similarity is also not evidence of learned features on its own. Two versions
are reported: Sim_F as written in the paper's Eq. 5, 1 − ‖K − K'‖² / (‖K‖² + ‖K'‖²), which
equals 2‖F_ab‖² / (‖F_aa‖² + ‖F_bb‖²) on the Gram matrices of the forms; and what the
authors' code computes (`src/analysis/similarity.py`), 2‖F_ab‖ / (‖F_aa‖ + ‖F_bb‖), with
unsquared norms, which reads higher.

| Between | Bilinear, Eq. 5 | Bilinear, code's version | TopK, Eq. 5 | TopK, code's version |
| --- | --- | --- | --- | --- |
| Different seeds | 0.833 (range 0.830 to 0.836) | 0.913 | 0.984 | 0.992 |
| Untrained autoencoders | 0.010 to 0.015 | not computed | 1.000 | not computed |
| Trained on random-weights Qwen | 0.806 | 0.902 | 0.926 | 0.962 |

For SAEs the score is saturated before training (8,192 directions span the
1,024-dimensional space). For bilinear models it separates trained from untrained. The
random-weights autoencoders score almost as high as real seeds; that score may be correct,
since their few collapsed forms are shared between the two seeds. The claim is narrow: a
high score alone does not show that useful features were learned.

### 4. The stable bilinear latents carry little of the reconstruction; in TopK they carry most

All five seeds, first 65,536 held-out tokens, θ = 0.7. One set of latents is kept and all
others are set to zero, without retraining. "Random" is three random sets of the same size
per seed. Product-space NMSE, 1 = nothing reconstructed; mean ± standard deviation over the
five seeds (`runs/seed_study/ablate_summary.json`).

| | Bilinear (all latents: 0.406) | random | TopK (all latents: 0.319) | random |
| --- | --- | --- | --- | --- |
| Stable set only (31% of bilinear latents, 34% of TopK latents) | 0.936 ± 0.001 | 0.785 ± 0.006 | 0.589 ± 0.006 | 0.851 ± 0.032 |
| Unstable set only (40% of latents in both) | 0.540 ± 0.011 | 0.727 ± 0.008 | 0.970 ± 0.001 | 0.822 ± 0.036 |
| Stable set removed | 0.451 ± 0.002 | 0.556 ± 0.006 | 0.879 ± 0.002 | 0.620 ± 0.050 |
| Unstable set removed | 0.825 ± 0.017 | 0.607 ± 0.010 | 0.414 ± 0.003 | 0.651 ± 0.042 |

The pattern is opposite in the two models, and the same in every seed. In the TopK SAE the
latents that reproduce are the ones doing the reconstruction, and the unstable 40%
contribute almost nothing. In the bilinear autoencoder the stable 31% contribute almost
nothing and the unstable 40% carry most of what the model reconstructs. The same holds at
θ = 0.49 (bilinear: stable set, 55% of latents, 0.836 ± 0.013 against 0.634 ± 0.009 for
random sets; unstable set, 21%, 0.666 ± 0.010 against 0.847 ± 0.006). The random-set
baselines for TopK vary by up to 0.1 between draws, because a few high-norm latents carry
much of its reconstruction.

The random sets match the named set in number of latents only. Stable bilinear latents are
smaller and sparser than average: by a proxy for each latent's contribution (mean squared
activation times squared form norm, `runs/seed_study/composite_energy_share.json`) the
stable set at θ = 0.7 holds 8.6% ± 0.4% of the total and the unstable set 75.8% ± 1.6%
(21.7% and 53.9% at θ = 0.49). So the bilinear result partly restates that stable latents
are small. Gerasimov et al. mask N stable against 4N unstable features to roughly match
expected active mass; their ablation and this one are not directly comparable.

What distinguishes the two groups (medians per group, θ = 0.7, mean over five seeds):

| Bilinear | Stable | Unstable | Spearman with mean best-match cosine |
| --- | --- | --- | --- |
| Hidden units read | 5.8 | 20.2 | −0.65 |
| Effective rank of the form | 1.8 | 3.2 | −0.64 |
| Hoyer density over tokens | 0.17 | 0.43 | −0.74 |
| Standard deviation of the activation | 5.9 | 16.0 | −0.62 |
| Norm of the form | 0.35 | 0.85 | −0.36 |

| TopK | Stable | Unstable | Spearman |
| --- | --- | --- | --- |
| Decoder norm | 1.06 | 0.77 | +0.79 |
| Firing rate | 0.19% | 0.20% | +0.26 |

Stable bilinear latents are small, sparse, close to rank two and read a handful of hidden
units. Unstable ones are large, dense and mix many hidden units. Unstable TopK latents are
the weakly trained ones (small decoder norm; at θ = 0.49, median norm 0.36 and 25% never
fire).

### 5. The unstable bilinear latents share a subspace across seeds, partly

Cross-seed explained variance: how much of one seed's set is captured by the top-r
directions of another seed's set, with size-matched sets.

| Bilinear, θ = 0.49, sets of 1,683 | r = 128 | r = 512 | r = 1,024 |
| --- | --- | --- | --- |
| Unstable set, same seed (ceiling) | 0.165 | 0.485 | 0.824 |
| Unstable set, another seed's unstable set | 0.087 | 0.310 | 0.513 |
| Control: random latents of the other seed | 0.016 | 0.113 | 0.191 |
| Control: the other seed's stable set | 0.008 | 0.025 | 0.052 |
| Chance (random subspace of the 524,800-dimensional space) | 0.0002 | 0.001 | 0.002 |

| TopK, θ = 0.7, sets of 2,756 | r = 128 | r = 512 |
| --- | --- | --- |
| Unstable set, same seed (ceiling) | 0.347 | 0.795 |
| Unstable set, another seed's unstable set | 0.271 | 0.633 |
| Control: random latents of the other seed | 0.255 | 0.632 |
| Chance (random subspace of the 1,024-dimensional space) | 0.125 | 0.500 |

The bilinear unstable set of one seed captures about three times more of another seed's
unstable set than random latents do. Relative to the random-latent baseline, the captured
variance at rank 512 is 53% of the way to the same-seed ceiling
((0.310 − 0.113) / (0.485 − 0.113)); at rank 1,024 it is 51%, at rank 128, 48%. Individual
unstable latents do not reproduce, but part of the variance they span does. This is the
bilinear counterpart of Gerasimov et al.'s finding for SAEs. For the TopK SAE here the
test has little power: the space has 1,024 dimensions and any 2,756 latents nearly span it.

### 6. Examples

Ten stable and ten unstable latents of seed 0 were drawn at random for each model and their
top-activating held-out tokens listed (`runs/examples/`). Read by one person who could see
the labels, so this is an impression and not a measurement.

- Bilinear, stable: all ten have a recognisable pattern at one end at least (for example
  " of" after a quantifier, a sentence-final full stop, "published in"). The two ends of a
  latent are usually unrelated patterns.
- Bilinear, unstable: about half have a recognisable pattern; the dense ones (Hoyer density
  above 0.5, 30 to 70 hidden units) show mixed tokens at both ends.
- TopK, stable: single-token or token-in-context features. TopK, unstable: four of ten
  never or almost never fire; the rest are weak or partial matches (best cosine 0.45 to 0.68)
  with recognisable patterns.

## Phase 1 at twice the default training length (2,048 steps)

The main study above uses the released default of 1,024 steps. The paper's appendix table
lists 2^11 steps (though its token count and the README point to 1,024; see Phase 0). To see whether the Phase 1 findings depend on that, three seeds of each model were
trained for 2,048 steps on a larger cache (17.8M tokens, extracted with the authors'
command from the same stream) and analysed the same way. With three seeds a latent is
stable if it reappears in both other seeds, which is an easier bar than four of four, so
the first three default-length seeds were re-analysed as a three-seed study for a like
for like comparison. Scores are on the 248,837 held-out tokens that share no sequence with
either cache (six of the 1,024 held-out sequences appear in the larger cache and were
dropped). Records: `runs/long/`, `runs/seed_study/*_long*`, `runs/seed_study/*_3seeds*`,
`runs/long_summary.json`. ± is the standard deviation over the three seeds.

| | Bilinear, 1,024 steps | Bilinear, 2,048 steps | TopK, 1,024 steps | TopK, 2,048 steps |
| --- | --- | --- | --- | --- |
| Held-out product NMSE | 0.4033 ± 0.0007 | 0.3779 ± 0.0008 | 0.3169 ± 0.0004 | 0.2920 ± 0.0004 |
| Stable at 0.49, any match | 0.613 ± 0.005 | 0.654 ± 0.008 | 0.662 ± 0.005 | 0.838 ± 0.002 |
| Stable at 0.7, any match | 0.374 ± 0.003 | 0.404 ± 0.009 | 0.402 ± 0.001 | 0.577 ± 0.002 |
| Unstable at 0.7 | 0.462 ± 0.008 | 0.407 ± 0.007 | 0.450 ± 0.002 | 0.261 ± 0.003 |
| Stable at 0.7, near-copies (≥ 0.9) merged | 0.260 ± 0.003 | 0.317 ± 0.002 | 0.402 | 0.577 |
| Stable at 0.7, optimal one-to-one | 0.251 ± 0.002 | 0.320 ± 0.001 | 0.368 ± 0.001 | 0.536 ± 0.002 |
| Stable at 0.7, mutual best match | 0.154 | 0.234 | 0.377 | 0.545 |
| Latents with a near-copy (≥ 0.9) in their own run | 30.3% | 22.1% | 0.0% | 0.0% |
| Share of stable latents (0.7) that have a near-copy | 56% | 40% | 0% | 0% |
| Hidden units that no latent reads | 7,276 to 7,397 | 2,318 to 2,668 | n/a | n/a |
| TopK latents that never fire on held-out tokens | n/a | n/a | 496 to 519 | 33 to 39 |

What changes with twice the training:

- **The SAE becomes much more stable, the bilinear model a little.** At 0.7 the SAE's
  stable fraction rises from 0.40 to 0.58 and the bilinear model's from 0.37 to 0.40 (0.26
  to 0.32 with near-copies merged). The SAE is ahead at every threshold from 0.3 to 0.9 at
  this length. At the rank-one-equivalent pair (bilinear at 0.49, SAE at 0.7) the two are
  about level: 0.65, or 0.59 with near-copies merged, against 0.58.
- **Near-copies recede, slowly.** 22% of bilinear latents against 30%, and the unused
  hidden units fall from about 7,300 to about 2,500 of 16,384. The authors' released
  model (64M to 134M tokens) has 1.5% and 367.
- **Most of the SAE's dead latents come alive** (about 500 to about 35), which is probably
  part of its stability gain: at the default length the unstable SAE latents were the
  weakly trained ones.

What does not change, the ablation (θ = 0.7, first 65,536 held-out tokens, three seeds;
random sets of the same size in brackets):

| | Bilinear, 1,024 steps | Bilinear, 2,048 steps | TopK, 1,024 steps | TopK, 2,048 steps |
| --- | --- | --- | --- | --- |
| All latents | 0.407 | 0.381 | 0.319 | 0.294 |
| Stable set only | 0.906 ± 0.024 (0.745) | 0.882 ± 0.001 (0.733) | 0.539 ± 0.005 (0.819) | 0.458 ± 0.001 (0.666) |
| Unstable set only | 0.522 ± 0.013 (0.688) | 0.549 ± 0.003 (0.719) | 0.957 ± 0.002 (0.766) | 0.976 ± 0.001 (0.895) |
| Stable set removed | 0.475 ± 0.014 (0.593) | 0.475 ± 0.002 (0.601) | 0.907 ± 0.002 (0.657) | 0.931 ± 0.000 (0.776) |
| Unstable set removed | 0.843 ± 0.015 (0.646) | 0.792 ± 0.012 (0.612) | 0.443 ± 0.002 (0.713) | 0.366 ± 0.004 (0.514) |
| Share of latents in the stable / unstable set | 37% / 46% | 40% / 41% | 40% / 45% | 58% / 26% |

At 2,048 steps the stable 40% of bilinear latents still reconstruct almost nothing
on their own (0.88, worse than a random 40% at 0.73) and the unstable 41% still carry most
of the reconstruction (0.55 against 0.72). The finding of Phase 1 section 4 is not an
artefact of the short training.

Not repeated at this length: the subspace analysis, the characterisation table, the
examples, the nulls (untrained and random-weights controls), and Phase 2.

## Phase 2: comparison at matched sparsity

All models have 8,192 latents and are trained on the same cache at the default length.
Scores are on the 250,367 held-out tokens, mean ± standard deviation over seeds (three
seeds per setting, five for the two main settings). Records: `runs/phase2`, `runs/phase2b`,
summary in `runs/phase2_summary.json`.

### 1. Reconstruction error and Hoyer density, measured the same way on every model

Hoyer density runs from 0 (one-hot) to 1 (uniform). "Per latent" is over tokens within a
batch of 8,192, averaged over latents that are active in the batch.

| Model | Setting | Seeds | Product NMSE | Vector NMSE | Hoyer per latent | Latents that never fire |
| --- | --- | --- | --- | --- | --- | --- |
| Bilinear (composite) | Hoyer weight 0.1 | 3 | 0.4104 ± 0.0009 | n/a | 0.428 | 0 |
| | 0.2 | 3 | 0.4057 ± 0.0001 | n/a | 0.359 | 0 |
| | 0.3 (paper's value) | 5 | 0.4029 ± 0.0007 | n/a | 0.318 | 0 |
| | 0.5 | 3 | 0.4021 ± 0.0015 | n/a | 0.272 | 0 |
| | 0.8 | 3 | 0.4134 ± 0.0016 | n/a | 0.233 | 0 |
| TopK, authors' (Muon) | k = 16 | 3 | 0.3985 ± 0.0003 | 0.2259 | 0.034 | 2,831 |
| | k = 32 | 5 | 0.3168 ± 0.0005 | 0.1740 | 0.040 | 502 |
| | k = 64 | 3 | 0.2408 ± 0.0010 | 0.1288 | 0.054 | 13 |
| | k = 128 | 3 | 0.1890 ± 0.0007 | 0.0994 | 0.076 | 29 |
| TopK, standard (Adam) | k = 16 | 3 | 0.3538 ± 0.0004 | 0.1980 | 0.032 | 2,492 |
| | k = 32 | 3 | 0.2848 ± 0.0001 | 0.1554 | 0.039 | 461 |
| | k = 64 | 3 | 0.2319 ± 0.0003 | 0.1242 | 0.051 | 2 |
| | k = 128 | 3 | 0.1921 ± 0.0001 | 0.1016 | 0.076 | 0 |

- **The Hoyer ranges do not overlap.** The bilinear models sit between 0.23 and 0.43, the
  TopK SAEs between 0.03 and 0.08. No Hoyer weight tried brings the bilinear model near the
  SAEs' density, so there is no point on the Hoyer axis where the two can be compared at
  equal sparsity. The paper's statement that the bilinear model is "less sparse" is right,
  by a factor of about four to ten on this measure.
- **The Hoyer weight barely moves the bilinear error.** Across an eightfold range of the
  weight the error stays between 0.402 and 0.413 while the density falls from 0.43 to 0.23.
- **On raw error the bilinear model with all latents active is level with a TopK SAE with
  16 active latents** (0.403 against 0.399, or 0.354 for the standard SAE), at this training
  length. The authors' longer-trained bilinear model scores 0.354 on the same tokens.

### 2. Is the paper's TopK baseline a fair one?

The paper's TopK SAE has no encoder bias, no decoder normalisation, and is trained with
Muon. The check: a standard TopK SAE (bias, unit-norm decoder, ReLU before top-k) trained
with Adam, and the authors' architecture trained with Adam. Learning rate chosen on a
validation split of the training cache, for k = 32, from {1e-4, 3e-4, 1e-3, 3e-3}; 1e-3 won
for both and was then used for every k.

| k = 32 | Seeds | Vector NMSE | Product NMSE |
| --- | --- | --- | --- |
| Authors' architecture, Muon (the paper's baseline) | 5 | 0.1740 ± 0.0003 | 0.3168 ± 0.0005 |
| Authors' architecture, Adam | 3 | 0.1617 ± 0.0006 | 0.2956 ± 0.0011 |
| Standard architecture, Adam | 3 | 0.1554 ± 0.0001 | 0.2848 ± 0.0001 |

The standard SAE is 10.7% better than the paper's baseline in vector NMSE at k = 32 and
12% better at k = 16, 4% better at k = 64, and 2% worse at k = 128. About two thirds of the gap at k = 32 comes from the optimiser. So the paper's
baseline is somewhat weak at small k, which means the paper's comparison, if anything,
flatters the bilinear model there. Single-seed learning-rate sweep (product NMSE at
1e-4 / 3e-4 / 1e-3 / 3e-3): standard 0.426 / 0.326 / 0.285 / 0.291; authors' architecture
with Adam 0.446 / 0.357 / 0.296 / 0.304.

Dead latents: at k = 16 about a third of the latents of either SAE never fire on the
held-out set; at k = 32, 6%; at k ≥ 64 almost none. The bilinear model has none by
construction. Dense latents: at k = 32, four to six latents of either
SAE fire on more than 10% of held-out tokens. The paper's SAE, which has no bias term, has
one latent that fires on 99.8% of tokens; the standard SAE's densest latent fires on 22%.
At k = 128, 126 to 161 latents fire on more than 10% of tokens in either SAE.

### 3. Error at matched L0: switching bilinear latents off after training

A bilinear latent is never exactly zero, so an L0 has to be imposed. For each token only
the k latents that deviate most from their learned offset are kept (in units of each
latent's standard deviation) and the rest are set to the offset. 65,536 held-out tokens,
three seeds per Hoyer weight (`runs/phase2/posthoc`, `runs/phase2b/posthoc`).

| Latents kept per token | 32 | 64 | 128 | 512 | 2,048 | all 8,192 |
| --- | --- | --- | --- | --- | --- | --- |
| Bilinear, Hoyer weight 0.1 | 0.821 ± 0.002 | 0.748 | 0.661 | 0.509 | 0.423 | 0.414 |
| Bilinear, 0.3 | 0.786 ± 0.001 | 0.701 | 0.609 | 0.470 | 0.411 | 0.407 |
| Bilinear, 0.8 | 0.747 ± 0.004 | 0.655 | 0.567 | 0.454 | 0.418 | 0.417 |
| TopK, authors' (trained at that k) | 0.317 | 0.241 | 0.189 | | | |
| TopK, standard (trained at that k) | 0.285 | 0.232 | 0.192 | | | |

With 32 latents per token the bilinear model leaves 75% to 82% of the product-space
variance unexplained, against 28% to 32% for a TopK SAE. It needs about 2,000 active
latents per token to get within 0.01 of its full reconstruction. A global threshold in
standard deviations instead of a per-token top-k gives the same curve within 0.011. A higher
Hoyer weight helps at small k (0.747 against 0.821) but nowhere near closes the gap.

This comparison is hard on the bilinear model: the SAE was trained for its k and the
bilinear model was not trained to be truncated. It shows that the bilinear code as trained
is not sparse in the L0 sense, and it bounds from above what truncation alone can do. It
does not show what a bilinear model trained with a hard sparsity constraint would reach.

## Predictions scored

Written before any training run (`PREDICTIONS.md`).

| # | Prediction | Outcome |
| --- | --- | --- |
| 1 | TopK stable fraction at 0.7 between 0.25 and 0.5 | Right: 0.339 |
| 2 | Bilinear stable fraction 0.1 to 0.3 at 0.49, below 0.1 at 0.7 | Wrong: 0.555 and 0.310 (0.434 and 0.197 with near-copies merged) |
| 3 | Bilinear less stable than TopK at the rank-one-equivalent thresholds | Wrong: 0.555 at 0.49 against 0.339 at 0.7 |
| 4 | Sim_F above 0.8 between seeds; unstable set's cross-seed explained variance well above the random-latent control | Right on both (0.833; 0.310 against 0.113 at rank 512), but Sim_F turned out not to be informative |
| 5 | Bilinear worse than TopK at matched L0 by a wide margin; Hoyer ranges do not overlap | Right on both (Phase 2) |
| 6 | Standard TopK within 10% of the paper's TopK in vector NMSE | Narrowly wrong at k = 32: the standard SAE is 10.7% better (0.1554 against 0.1740); within 10% at k = 64 and 128 |
| 7 | Two runs with the same seed not bit-identical, but over 90% of latents match | Every latent matches at cosine 1.000; bit identity was not checked |

The two wrong predictions share a cause that was not anticipated: many bilinear latents are
simple copies of single hidden units, and those reproduce well.

## Checks on the method (no real data involved)

60 unit and fabricated-data tests pass (`python -m pytest tests -q`), including:

- the Gram shortcut against explicit d×d forms, dense and sparse C, to 1e-9;
- agreement with the authors' tensor-network similarity code;
- a run whose forms are transposed (same latents, different antisymmetric part) is a perfect
  match under the symmetric cosine and not under the plain one;
- cross-seed explained variance against an explicit SVD projection, and its chance level r/D;
- on fabricated runs with 20 shared latents plus 30 latents redrawn inside one shared
  15-dimensional subspace, the pipeline labels the shared ones stable, the redrawn ones
  unstable, and gives the unstable set a cross-run explained variance of 1.0 at rank 15,
  against 0.05 by chance; with no shared subspace it returns the chance level.
