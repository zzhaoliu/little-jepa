# Status (overwritten, never appended; last update 2026-12-14)

**World:** Push-T (world 3; docs/worlds/PUSH-T.md). Point mass and Two-Room are closed (docs/milestones/).

**Stage A (now): reproduce LeWM on Push-T, then bisect toward our failing recipe** (why: docs/COLLABORATION.md).
1. **Reproduce:** train LeWM ourselves, from pixels, two loss terms (next-latent prediction + SIGReg). Target: the score its
   released model gets on our machine, **87.6%** (5 seeds, 82-92; E50), not the paper's 96%. On our 20-task benchmark the
   released model gets 70%.
2. **Find the cheapest working length:** the shortest run where LeWM clearly plans. The full run is ~140k steps, about
   30 h and $7 on the $0.24/h card at 0.773 s per step, so it can't be repeated for every bisection step.
3. **Bisect at that length, one factor at a time.** The differences from our recipe:
   training data (expert demonstrations vs our exploration); encoder (ViT vs CNN) and image size (224 vs 64 px); predictor
   (transformer with AdaLN vs MLP); moves per predictor step (5 vs 1); move and pixel normalisation; training length.
   Not differences: both use SIGReg, and both have one latent vector per frame.
4. **Explain** each factor that matters: mechanism, what it prevents, failure signature, prediction.

**Waiting for:** the learner's first hypothesis (which difference breaks our recipe, and why). It becomes E54; E53 is closed.
**Before any run:** LeWM's training file is 43 GB; our Pods had a 50 GB disk. Plan disk, download and cost first.

**Observed so far (E53, docs/experiments/PUSH-T.md, index at the top):**
- Planner: LeWM's loop is ported, bit-identical (item 29). Perfect physics + true distance: 90% on the 20 tasks.
- Our encoder with true futures: 90% (items 28, 30). With our own predictor: 5-10% (items 30, 33).
- Our MLP predictor uses the moves on true states (item 32), not on the E53 latent (real/zero error 0.99; with embedded
  moves 0.89; item 33).
- Our CNN + LeWM's predictor and most of its recipe: uses the moves, the latent loses the T, 10% at 100k (item 31).
- The bring-up model reads the pusher to 9.6 u, uses the moves (0.046) and plans 30%, without the angle; E53-setting models
  read it to 40-67 u and ignore the moves (item 34, inconclusive by its rule; cause not established).

**On hold:** the SIGReg-strength test; freezing the encoder and training a predictor on top.

**After Push-T:** Stage B, long horizon with hierarchical representation and planning (H-JEPA; AntMaze), same pattern.
GOALS.md currently lists a planar arm next; the learner decides the order.

**Cloud:** RunPod, `docs/CLOUD-GPU.md`. No Pod up (checked 2026-12-14).
