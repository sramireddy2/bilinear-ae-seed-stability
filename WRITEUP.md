# Are bilinear autoencoder latents reproducible across seeds, and how do they compare to SAEs at matched sparsity?

*A small extension of Dooms, Gauderis et al., "Bilinear autoencoders find interpretable
manifolds" (arXiv 2605.08891). Draft, 2026-12-19. Full tables: [RESULTS.md](RESULTS.md).*

## Takeaway

By the standard definition, a bilinear autoencoder's latents reappear across random seeds
about as often as a TopK SAE's: 31% against 34% of latents are found in all four other
seeds at cosine 0.7, with 0% for untrained autoencoders. But the two models reproduce
different things. In the TopK SAE the latents that reproduce are the ones doing the
reconstruction. In the bilinear autoencoder, at the default training length, they are
mostly small near-copies of single hidden units: kept alone they reconstruct almost nothing
(error 0.94 against 0.41 for the full model), while the 40% of latents that reproduce in no
other seed carry most of the reconstruction. Those unstable latents do share part of their
subspace across seeds. At matched sparsity the bilinear model is far behind: with 32
latents switched on per token its error is PH2_BIL32 against PH2_TOPK32 for the TopK SAE.
The main caveat is training length: the authors' longer-trained released model has almost
none of the near-copies, so the seed result should be re-measured at full length before it
is taken as a property of the method.

## Setup

- Model and data as in the paper: `Qwen/Qwen3.5-0.8B`, layer 18, MLP input, FineWeb-Edu.
  The authors' code is used unmodified at a pinned commit.
- Five seeds each of the composite bilinear autoencoder (8,192 latents, Hoyer weight 0.3)
  and the TopK SAE (k = 32, 8,192 latents), at the released default training length
  (1,024 steps, 8.4M tokens). Only the initialisation differs between seeds.
- Seed analysis after Gerasimov et al. (arXiv 2606.12138): a latent is *stable* if its best
  cosine match is at least θ in every other seed, *unstable* if in none. Bilinear latents
  are compared as symmetric forms.
- Every number has a baseline next to it: untrained autoencoders, the same seed trained
  twice, autoencoders trained on a randomly initialised Qwen, random sets of latents.
- Evaluation on 250,367 held-out tokens that share no sequence with the training cache.
  Errors are product-space NMSE (the paper's metric), so the two model types are on one
  scale.
- Predictions were written down before any training run; they are scored at the end.

## 1. The stable fractions are similar

![Stable fraction against the match threshold](figures/stability_vs_threshold.png)

*Left: fraction of latents found in every other seed, counting any match. Right: the same
after latents that are near-copies of each other within one seed are merged. Dashed: the
same autoencoders trained on a randomly initialised Qwen (two seeds). Dotted: untrained
autoencoders.*

| Stable fraction | θ = 0.49 | θ = 0.7 |
| --- | --- | --- |
| Bilinear, any match counts | 0.555 ± 0.007 | 0.310 ± 0.001 |
| TopK, any match counts | 0.618 ± 0.005 | 0.339 ± 0.003 |
| Bilinear, near-copies merged | 0.434 | 0.197 |
| TopK, near-copies merged | 0.618 | 0.339 |
| Untrained autoencoders, either type | 0.000 | 0.000 |

Which thresholds are comparable is a judgement call. Forms built from vectors that match at
cosine 0.7 match at 0.49, so one can argue for comparing bilinear at 0.49 with TopK at 0.7,
which favours the bilinear model (0.56 against 0.34). At equal thresholds the two are close.
I do not think either reading settles it, because of what follows.

## 2. What reproduces in the bilinear model is mostly copies of single hidden units

30% of the bilinear latents have another latent in the same run at |cosine| ≥ 0.9. For the
TopK SAE that number is 0.0%. The copies are several latents reading the same hidden unit
(98% share their top hidden unit with their copy), and 45% of the 16,384 hidden units are
read by no latent at all. The stable latents are mostly these copies: 61% of stable latents
have a near-copy in their own run, against 5% of unstable ones. Stable
latents are small, sparse and close to rank two; unstable ones are large, dense and mix
about 20 hidden units.

The copies are a feature of the short training, not of the architecture: the authors'
released model, trained 8 to 16 times longer, has 1.5% near-copies and 367 unused hidden
units.

## 3. The stable bilinear latents carry little of the reconstruction

![Error with only one set of latents kept](figures/ablation_sets.png)

*Product-space error when only the stable or only the unstable latents are kept, against
random sets of the same size (grey). Dots are the five seeds. Dashed line: all latents.*

Keeping only the stable 31% of bilinear latents gives an error of 0.94, worse than a random
31% (0.79). Keeping only the unstable 40% gives 0.54, against 0.73 for a random 40% and 0.41
for the full model. The
TopK SAE is the reverse: its stable 34% alone reach 0.59 and its unstable 40% alone reach
0.97. This holds in all five seeds (standard deviations 0.001 to 0.011). So "a third of the latents are stable" means opposite things for the two models. In
the bilinear model the part of the dictionary that does the work is the part that does not
reproduce latent by latent.

## 4. The unstable bilinear latents share part of their subspace

![Cross-seed explained variance](figures/subspace_ev_composite.png)

*How much of one seed's unstable set is captured by the top-r directions of another seed's
unstable set (solid blue), against the same-seed ceiling (dotted blue), random latents of
the other seed (grey) and a random subspace (dotted grey). Dashed black: the stable sets.*

At rank 512 another seed's unstable set captures 0.31 of the variance of this seed's
unstable set. Random latents of the other seed capture 0.11, the same seed's own top
directions 0.49. So the unstable latents are not noise: about 60% of the subspace they span
is found again in another seed, although the individual latents are not. This matches what
Gerasimov et al. report for SAEs. For the TopK SAE in this setup the same test has little
power, because any few thousand directions nearly span a 1,024-dimensional space.

## 5. Two controls that changed how I read the metrics

**A collapsed dictionary scores as fully stable.** Bilinear autoencoders trained on a
randomly initialised Qwen reconstruct nothing (error 1.00), yet 98% of their latents are
"stable" at 0.7. Their 8,192 latents have collapsed into about 60 distinct forms, which are
the same in both seeds. TopK SAEs on the same activations show 0.5% stable. A stable
fraction therefore has to be read together with the number of distinct latents and the
reconstruction error.

**The paper's global similarity does not separate real from random.** Sim_F (the paper's
Eq. 5) is 0.83 between bilinear seeds and 0.81 between the random-weights-model
autoencoders. For SAEs it is 1.00 before any training.

![Global similarity with its baselines](figures/global_similarity.png)

## 6. At matched sparsity the bilinear model is far behind

![Error against L0](figures/error_vs_l0.png)

*Bilinear latents are switched off after training, keeping the k per token that deviate
most from their resting value. SAE points are separately trained models.*

PH2_SECTION

## Reproduction of the paper's numbers

| Model | Paper | Here (training tokens) |
| --- | --- | --- |
| Authors' pretrained composite | 0.352 | 0.357 |
| TopK k = 32, vector space | 0.1748 | 0.1753 |
| TopK k = 32, product space | 0.3194 | 0.3188 |
| Composite, retrained at the released defaults | 0.3809 | 0.4067 ± 0.0007 (5 seeds) |
| Dense-C ("quadratic"), retrained | 0.3301 | 0.3450 |
| Atomic, retrained | 0.3965 | 0.4320 |

The pretrained model and the TopK baseline reproduce to three decimals. The retrained
bilinear models are 5% to 9% worse than the paper's Fig. 4. This is not an evaluation
difference (the error formula agrees with an explicit computation and with the authors' own
code to 2e-15, and scoring exactly as their figure script does changes nothing). The likely
cause is training length: the paper's appendix lists twice as many steps as the released
config runs, and in a sweep the error is still falling by about 0.035 per doubling of steps
at the default length. I could not confirm this with a run at twice the length, because the
training cache I extracted is too small for it.

## Limitations

- **Training length.** All seed runs use the released default length. The retrained
  bilinear models are worse than the paper's and have 30% near-copy latents against 1.5% in
  the authors' longer-trained model. The bilinear seed results may look different at full
  length. This is the first thing to re-measure.
- One model, one layer, one dictionary size, one k and one Hoyer weight for the seed study.
- Four other seeds per latent, so the reappearance score takes five values. Gerasimov et al.
  use 95.
- Cosine thresholds are applied in spaces of very different dimension (1,024 for SAE
  directions, 524,800 for symmetric forms). No threshold mapping is clearly right; I report
  0.49 and 0.7 for both.
- The ± values are over five anchor seeds that share runs, so they understate the
  uncertainty.
- The ablation zeroes latents without retraining, with three random sets per seed as the
  baseline.
- The matched-L0 comparison switches bilinear latents off after training. A bilinear model
  trained with a hard sparsity constraint could do better; the curve is a lower bound on
  the method, not a verdict.
- The examples were read by one person who could see the labels.
- Not done: downstream cross-entropy when the reconstruction is spliced into the model, and
  pooling latents across seeds.

## Predictions, scored

Seven predictions were recorded before training. Four were right (TopK stable fraction;
shared unstable subspace; bilinear far worse at matched L0; Hoyer ranges do not overlap).
Two were wrong, both in the same direction: I expected the bilinear latents to be clearly
less stable than TopK's (0.1 to 0.3 at 0.49, under 0.1 at 0.7) and they were 0.56 and 0.31.
I had not anticipated that many bilinear latents are copies of single hidden units, which
reproduce well. PH2_PRED6

## Code

Repository: REPO_LINK. Every number is in a JSON record under `runs/` with the commit hash,
configuration and seed. `python -m pytest tests -q` runs the unit tests of every metric
against explicit computation on small sizes.
