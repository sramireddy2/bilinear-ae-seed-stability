# Are bilinear autoencoder latents reproducible across seeds, and how do they compare to SAEs at matched sparsity?

*A small extension of Dooms, Gauderis et al., "Bilinear autoencoders find interpretable
manifolds" (arXiv 2605.08891). Draft, 2026-12-19. Full tables: [RESULTS.md](RESULTS.md).*

## Takeaway

At the released default training length, a bilinear autoencoder's latents reappear across
random seeds about as often as a TopK SAE's: 31% against 34% of latents are found in all
four other seeds at cosine 0.7, with 0% for untrained autoencoders. With twice the
training (2,048 steps), the SAE pulls ahead: 58% against 40% (three seeds, found in both others; the
same count at the default length gives 40% against 37%). At both lengths the two models
reproduce different things. In the SAE the latents that reproduce are the ones doing the
reconstruction. In the bilinear autoencoder they are small, sparse latents, many of them
near-copies that read a single hidden unit: kept alone they reconstruct almost nothing
(error 0.88 to 0.94, against 0.38 to 0.41 for the full model), while the 40% of latents
that reproduce in no other seed carry most of the reconstruction. Those unstable latents do
share part of their subspace across seeds. At matched sparsity the bilinear model is far
behind: with 32 latents switched on per token its error is 0.79 against 0.32 for the SAE.
Two side results matter for reading the paper. A high global similarity score does not by
itself show that useful features were learned: autoencoders that reconstruct nothing score
0.81, real seeds 0.83. And at the paper's stated training length I reproduce its TopK
number but not its composite number, which I match only at twice that length, for a reason
I have not identified. One caveat applies to all the bilinear results: the authors' README
mentions a decorrelation penalty that the released training code does not apply, so my
retrained models lack it. If that penalty matters, the near-copy, stability and ablation
results could change.

## Setup

- Model and data as in the paper: `Qwen/Qwen3.5-0.8B`, layer 18, MLP input, FineWeb-Edu.
  The authors' code is used unmodified at a pinned commit.
- Main study: five seeds each of the composite bilinear autoencoder (8,192 latents, Hoyer
  weight 0.3) and the TopK SAE (k = 32, 8,192 latents) at the released default length
  (1,024 steps, 8.4M tokens). Only the initialisation differs between seeds.
- Training-length check: three seeds each at 2,048 steps. The paper's appendix and the
  authors' README give about 8M tokens (1,024 steps) for its Fig. 4; the same appendix table
  lists 2^11 steps.
- Seed analysis after Gerasimov et al. (arXiv 2606.12138): a latent is *stable* if its best
  cosine match is at least θ in every other seed, *unstable* if in none. Bilinear latents
  are compared as symmetric forms.
- Every number has a baseline next to it: untrained autoencoders, the same seed trained
  twice, autoencoders trained on a randomly initialised Qwen, random sets of latents.
- Evaluation on about 250,000 held-out tokens that share no sequence with the training
  data. Errors are product-space NMSE (the paper's metric), so both model types are on one
  scale.
- Predictions were written down before any training run; they are scored at the end.

## 1. Stable fractions: similar at the default length, the SAE ahead at twice that

![Stable fraction against the match threshold](figures/stability_vs_threshold.png)

*Default length, five seeds. Left: fraction of latents found in every other seed, counting
any match. Right: the same after latents that are near-copies of each other within one seed
are merged. Dashed: the same autoencoders trained on a randomly initialised Qwen (two
seeds). Dotted: untrained autoencoders.*

| Default length, five seeds: stable fraction | θ = 0.49 | θ = 0.7 |
| --- | --- | --- |
| Bilinear, any match counts | 0.555 ± 0.007 | 0.310 ± 0.001 |
| TopK, any match counts | 0.618 ± 0.005 | 0.339 ± 0.003 |
| Bilinear, near-copies merged | 0.434 | 0.197 |
| TopK, near-copies merged | 0.618 | 0.339 |
| Untrained autoencoders, either type | 0.000 | 0.000 |

With three seeds, "stable" means found in both other seeds, which is easier, so the
training-length check has its own default-length column computed the same way:

| Three seeds, θ = 0.7 | Bilinear, 1,024 steps | Bilinear, 2,048 steps | TopK, 1,024 steps | TopK, 2,048 steps |
| --- | --- | --- | --- | --- |
| Held-out error | 0.403 | 0.378 | 0.317 | 0.292 |
| Stable, any match counts | 0.374 | 0.404 | 0.402 | 0.577 |
| Stable, near-copies merged | 0.260 | 0.317 | 0.402 | 0.577 |
| Stable, one-to-one matching | 0.251 | 0.320 | 0.368 | 0.536 |
| Latents with a near-copy in their own run | 30% | 22% | 0% | 0% |

Standard deviations over the three seeds are at most 0.009. Doubling the training raises
the SAE's stable fraction by 0.17 and the bilinear model's by 0.03 to 0.07, depending on
the counting rule.

Which thresholds are comparable is a judgement call. Forms built from vectors that match at
cosine 0.7 match at 0.49, so one can argue for comparing bilinear at 0.49 with TopK at 0.7.
On that reading the bilinear model is ahead at the default length (0.56 against 0.34) and
the two are about level at 2,048 steps (0.65, or 0.59 with near-copies merged, against
0.58). At equal thresholds the SAE is ahead at 2,048 steps at every threshold. I do not think the threshold question needs settling, because of what follows.

## 2. What reproduces in the bilinear model: small latents, many of them copies

At the default length, 30% of the bilinear latents have another latent in the same run at
|cosine| ≥ 0.9. For the TopK SAE that number is 0.0%. The copies are several latents
reading the same hidden unit (98% share their top hidden unit with their copy), and 45% of
the 16,384 hidden units are read by no latent at all. Of the stable latents, 61% have a
near-copy in their own run, against 5% of the unstable ones. Stable latents are small,
sparse and close to rank two; unstable ones are large, dense and mix about 20 hidden units.

The copies recede with training but slowly: 22% of latents at 2,048 steps (40% of the
stable ones). The authors' released model has 1.5%, and it differs from my runs in two
ways that I cannot separate. It saw four to eight times more tokens again. And it may have
been trained with a loss term mine lack: the authors' README says the paper runs used a
"default penalty=0.1" and describes the long run behind the released model as having a
"closed-form decorrelation penalty". In the released code that setting exists but the loss
never uses it (the loss is reconstruction error plus the Hoyer term), and the paper does
not mention it. A decorrelation penalty would act directly against near-copies. So the
near-copies here may come from short training, from the missing penalty, or both. This is
unconfirmed. The README's wording is the only evidence: the released model's config does
carry `penalty: 0.1`, but so does every model I retrained, because it is the default.

## 3. The stable bilinear latents carry little of the reconstruction

![Error with only one set of latents kept](figures/ablation_sets.png)

*Default length. Product-space error when only the stable or only the unstable latents are
kept, against random sets of the same size (grey). Dots are the five seeds. Dashed line:
all latents.*

Keeping only the stable 31% of bilinear latents gives an error of 0.94, worse than a random
31% (0.79). Keeping only the unstable 40% gives 0.54, against 0.73 for a random 40% and 0.41
for the full model. The TopK SAE is the reverse: its stable 34% alone reach 0.59 and its
unstable 40% alone reach 0.97. This holds in all five seeds (standard deviations 0.001 to
0.011).

It also holds at 2,048 steps (three seeds, θ = 0.7):

| Error with one set kept (random set of the same size) | Bilinear, 2,048 steps | TopK, 2,048 steps |
| --- | --- | --- |
| All latents | 0.381 | 0.294 |
| Stable set only (40% of bilinear latents, 58% of TopK) | 0.882 (0.733) | 0.458 (0.666) |
| Unstable set only (41%, 26%) | 0.549 (0.719) | 0.976 (0.895) |

So "40% of the latents are stable" means opposite things for the two models. In the
bilinear model the part of the dictionary that does the work is the part that does not
reproduce latent by latent.

## 4. The unstable bilinear latents share part of their subspace

![Cross-seed explained variance](figures/subspace_ev_composite.png)

*Default length. How much of one seed's unstable set is captured by the top-r directions of
another seed's unstable set (solid blue), against the same-seed ceiling (dotted blue),
random latents of the other seed (grey) and a random subspace (dotted grey). Dashed black:
the stable sets.*

At rank 512 another seed's unstable set captures 0.31 of the variance of this seed's
unstable set. Random latents of the other seed capture 0.11, the same seed's own top
directions 0.49. So the unstable latents are not noise: the captured variance at rank 512
is about 53% of the way from the random-latent baseline to the same-seed ceiling
((0.31 − 0.11) / (0.49 − 0.11)), although the individual latents do not reappear. This matches what
Gerasimov et al. report for SAEs. For the TopK SAE in this setup the same test has little
power, because any few thousand directions nearly span a 1,024-dimensional space.

## 5. Two controls that changed how I read the metrics

**A collapsed dictionary scores as fully stable.** Bilinear autoencoders trained on a
randomly initialised Qwen reconstruct nothing (error 1.00), yet 98% of their latents are
"stable" at 0.7. Their 8,192 latents have collapsed into about 60 distinct forms, which are
the same in both seeds. TopK SAEs on the same activations show 0.5% stable. A stable
fraction therefore has to be read together with the number of distinct latents and the
reconstruction error.

**A high global similarity does not by itself show that useful features were learned.**
Sim_F as written in the paper's Eq. 5 is 0.83 between bilinear seeds and 0.81 between the
random-weights-model autoencoders. The score for the latter may well be correct, since
their collapsed forms really are shared between the two seeds; the point is that the score
cannot tell that case from a trained model. For SAEs Eq. 5 gives 1.00 before any training.
The authors' code (`src/analysis/similarity.py`) computes a different quantity, with
unsquared norms, which reads higher: 0.91 between bilinear seeds and 0.90 for the
random-weights case. The figure shows Eq. 5.

![Global similarity with its baselines](figures/global_similarity.png)

## 6. At matched sparsity the bilinear model is far behind

![Error against L0](figures/error_vs_l0.png)

*Default length. Bilinear latents are switched off after training, keeping the k per token
that deviate most from their resting value. SAE points are separately trained models.*

| Latents on per token | 32 | 64 | 128 | 2,048 | all 8,192 |
| --- | --- | --- | --- | --- | --- |
| Bilinear, Hoyer weight 0.3 | 0.786 | 0.701 | 0.609 | 0.411 | 0.407 |
| Bilinear, Hoyer weight 0.8 | 0.747 | 0.655 | 0.567 | 0.418 | 0.417 |
| TopK SAE, the paper's | 0.317 | 0.241 | 0.189 | | |
| TopK SAE, standard | 0.285 | 0.232 | 0.192 | | |

Three seeds per point; standard deviations are at most 0.006 and smaller than the markers.

- **At 32 active latents per token the bilinear model's error is 0.79 against 0.32.** It
  needs about 2,000 active latents to come within 0.01 of its own full reconstruction.
- **Hoyer density cannot match the two either.** Measured identically on both, the bilinear
  models sit at 0.23 to 0.43 over an eightfold range of the Hoyer weight, the SAEs at 0.03
  to 0.08. The ranges do not overlap, and the Hoyer weight barely changes the bilinear error
  (0.402 to 0.413).
- **The paper's TopK baseline is not too strong.** A standard TopK SAE (encoder bias,
  unit-norm decoder, Adam, learning rate chosen on a validation split) is 11% better than
  the paper's at k = 32 and level with it at k = 128.

The truncation is hard on the bilinear model, which was not trained to be truncated. The
result says the code as trained is not sparse in the L0 sense. It does not say what a
bilinear model trained with a hard sparsity constraint would reach.

## Reproduction of the paper's numbers

Product-space error on training tokens, as in the paper's Fig. 4.

| Model | Paper | Here, 1,024 steps (released default) | Here, 2,048 steps |
| --- | --- | --- | --- |
| Authors' released composite (their weights) | 0.352 | 0.357 | |
| TopK k = 32 | 0.3194 | 0.3188 | 0.2937 ± 0.0004 |
| Composite | 0.3809 | 0.4067 ± 0.0007 | 0.3815 ± 0.0008 |
| Dense-C ("quadratic"), one seed | 0.3301 | 0.3450 | 0.3368 |
| Atomic, 8,192 latents, one seed | 0.3965 | 0.4320 | 0.4292 |

The TopK baseline reproduces to three decimals at the released default length (0.3188
against 0.3194), and the authors' released model to within 1.5% (0.357 against 0.352). The
retrained composite model does not: 0.407 against 0.381 at 1,024 steps. At 2,048 steps
three seeds give 0.3815, which matches the paper's 0.3809. The dense-C model comes within
2% at 2,048 steps (0.337 against 0.330). The atomic model does not move with training
length (0.429 against 0.397); the paper's bar lies between my 8,192-latent and
16,384-latent atomic runs (0.432 and 0.372 at the default length), so it may be a model of
a different size.

I do not know why the composite number needs 2,048 steps here. The paper's appendix table
gives about 8M tokens in total, the authors' README gives `steps=1024` for all the paper's
runs, composite and TopK alike, and the appendix says the 64M-token viewer model was
trained 8x longer than Fig. 4. All of these mean 1,024 steps; only the step count in that
same table, 2^11, disagrees. So I have no reason to think the two models in Fig. 4 were
trained for different lengths. What I can say is that my TopK run matches at 1,024 steps
and my composite runs match only at 2,048. Candidate causes I have not tested: the
decorrelation penalty described in section 2, which my runs lack; the batch size, which
was halved in the repository in April 2026; and other differences between the released
code and the code that made the figure. Training length is one way to close the gap, not
a demonstrated cause.

A question for the authors: which training length, and which loss, produced the composite
bar in Fig. 4? If length does matter, note that a TopK SAE at 2,048 steps scores 0.294.

## Limitations

- **A possibly missing loss term.** The authors' README and the released model's config
  point to a decorrelation penalty that the released training code does not apply (section
  2). My retrained bilinear models were trained without it. If the authors' models had it,
  the near-copy latents, the stable fractions and the ablation result for the bilinear
  model could all be different from what a faithful retraining would give. Unconfirmed.
- **Training length.** The main seed study is at the released default length; the check at
  2,048 steps has three seeds, not five. The released model, trained four to eight times
  longer again, has almost no near-copy latents, and no seed study exists at that length.
  The trend from 1,024 to 2,048 steps (bilinear stability up a little, SAE stability up a
  lot, the ablation pattern unchanged) may not continue.
- One model, one layer, one dictionary size, one k and one Hoyer weight for the seed study.
- Two to four other seeds per latent. Gerasimov et al. use 95.
- Cosine thresholds are applied in spaces of very different dimension (1,024 for SAE
  directions, 524,800 for symmetric forms). No threshold mapping is clearly right; I report
  0.49 and 0.7 for both.
- The ± values are over seeds that share runs, so they understate the uncertainty.
- The ablation zeroes latents without retraining, and its random sets match the named set
  in number of latents only. Stable bilinear latents are smaller and sparser than average:
  by a proxy for each latent's contribution (mean squared activation times squared form
  norm) the stable 31% hold 9% of the total and the unstable 40% hold 76%. So the result
  partly restates that stable latents are small. Gerasimov et al. mask N stable against 4N
  unstable features to roughly match expected active mass, so their ablation and this one
  are not directly comparable.
- The matched-L0 comparison switches bilinear latents off after training, at the default
  length only. A bilinear model trained with a hard sparsity constraint could do better;
  the curve is not a verdict on the method.
- Examples of ten stable and ten unstable latents per model were read by one person who
  could see the labels (stable ones look like clean token patterns in both models; details
  in RESULTS.md).
- Not done: downstream cross-entropy when the reconstruction is spliced into the model, and
  pooling latents across seeds.

## Predictions, scored

Seven predictions were recorded before training ([PREDICTIONS.md](PREDICTIONS.md)), for
the default training length.

- Right, four: the TopK stable fraction (predicted 0.25 to 0.5, found 0.34); a shared
  subspace for the unstable set; bilinear far worse at matched L0, with Hoyer ranges that do
  not overlap; two runs with the same seed match (every latent at cosine 1.000; whether
  they are bit-identical was not checked).
- Wrong, two, in the same direction: I expected the bilinear latents to be clearly less
  stable than TopK's (0.1 to 0.3 at threshold 0.49, under 0.1 at 0.7). They were 0.56 and
  0.31. I had not anticipated that many bilinear latents are small copies of single hidden
  units, which reproduce well.
- Narrowly wrong, one: I expected a standard TopK SAE to land within 10% of the paper's
  baseline. It is 11% better at k = 32.

## Code

Repository: <https://github.com/sramireddy2/bilinear-ae-seed-stability>. Every number is in a JSON record under `runs/` with the commit hash,
configuration and seed. `python -m pytest tests -q` runs the unit tests of every metric
against explicit computation on small sizes.
