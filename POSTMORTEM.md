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

- Extract a training cache large enough for the paper's training length before anything
  else. The reproduction gap in Phase 0 pointed at training length on the first day. The
  direct test (a larger cache, three seeds at 2,048 steps) was only run at the very end,
  and it closed the gap and changed the headline comparison. The main five-seed study
  should have been at 2,048 steps.
- Check the memory guard against the largest job before relying on it: the guard installed
  after the freeze killed the second extraction at 26 GB, which cost ten minutes and needed
  a swap file.
- Put the duplicate count and the reconstruction error next to every stability number from
  the start.

## Open items

- No seed study at the released model's training length (64M to 134M tokens), where
  near-copy latents have almost disappeared.
- Why the paper's Fig. 4 numbers reproduce with the bilinear models at 2,048 steps and the
  TopK baseline at 1,024. A question for the authors.
- What the collapsed forms of the random-weights control are.
- Whether a bilinear model trained with a hard sparsity constraint closes the matched-L0 gap.
