# Post-mortem

Written 2026-12-19, at the end of the GPU work. What went wrong, what caught it, and what I
would do differently.

## Things that went wrong

1. **The instance froze once.** Three jobs were started at the same time and the dataset
   stream of one of them took 24 GB of the 32 GB of host memory. Cost: a reboot and about
   30 minutes. Fixes: an out-of-memory guard on the instance, the random-model cache built
   from the stored token sequences instead of the stream, and one GPU stage at a time.
2. **The shutdown timer was lost in that reboot.** It was re-armed by hand. A cost limit
   that lives only in a running process is not a limit; it should be re-armed at boot.
3. **Two "is a process running" checks matched their own command line.** The sync helper
   refused to sync and one queue script would have waited forever. Both were caught within
   a minute because the output was read straight away.
4. **A first held-out set would have been 60% training text.** A different stream seed
   reshuffles the same first buffer of the dataset. The row-hash exclusion step caught it.
5. **The planted duplicates in one of my own tests were noisier than the level being
   tested.** The test failed, correctly; the fault was in the test's setup.
6. **Two predictions were wrong** (bilinear stable fraction, and bilinear against TopK). I
   reasoned from "each composite latent mixes many hidden units" and missed that after a
   short training many latents read a single hidden unit.

## What the checks bought

- The random-weights control was planned as a routine null. It turned out to be the most
  informative run: it showed that a collapsed dictionary scores 98% stable and that the
  paper's global similarity does not separate a real model from a random one. Without it
  the similar stable fractions of the two models would have been the headline.
- Looking at within-run duplicates was prompted by that control, not planned. The plan's
  many-to-one matching rule hides duplicates by construction.
- The ablation against random sets of the same size is what turned "stable latents are
  small" from a description into a result.

## What I would do differently

- Extract a training cache large enough for a run at twice the default length before
  anything else. The reproduction gap in Phase 0 points at training length, and the cache
  size is the only reason it was not tested directly.
- Run the seed study at the paper's full training length for at least three seeds, since
  the duplicate latents appear to be a short-training effect.
- Put the duplicate count and the reconstruction error next to every stability number from
  the start.

## Open items

- The Phase 0 gap for retrained bilinear models (5% to 9%) is explained only by a trend,
  not by a matching run.
- What the collapsed forms of the random-weights control are.
- Whether the unstable, high-variance bilinear latents become stable with longer training.
