# Status (overwritten, never appended; last update 2026-12-08)

**World:** Push-T (world 3; docs/worlds/PUSH-T.md). Point mass and Two-Room are closed
(docs/milestones/).

**Current question:** why does our JEPA latent not encode the T's angle, when LeWM's does?
Running as E50, the time-boxed dead-end check (docs/experiments/PUSH-T.md).

**Done (E50):**

- Part 1: LeWM runs on the M1 from the released model (`~/Projects/le-wm`, branch `mac-local`,
  changes in its LOCAL-CHANGES.md): **87.6%** over 5 seeds (82-92), 8.4 points under the paper's
  96%, so NOT reproduced; cause unknown (timeline: docs/explainers/LEWM.md section 11).
- Part 2, corrected 2026-11-30 (first split leaked): split by demonstration, the linear angle
  R^2 is 0.875 on z (0.890 on 21 unseen demos), 0.940-0.949 on CLS, about 0 for random weights.
  The angle is encoded; z narrowly misses the 0.9 line. See E50's update for all corrections.

- Part 3, 2026-11-30: LeWM on 21 unseen demonstrations 81.9%, on 21 seen ones 88.1%; gap 6.2 points,
  95% interval -0.3 to 13.2: **inconclusive** (difficulty-matched 5.9, same verdict). It plans on
  unseen data, so it is no dead end; more of the same runs would not settle the inflation question.

**E51 paused (2026-12-08, the learner):** back to the main problem. Stage 0 results stand (E51 item 9).

**E52 done (2026-12-08): the data is ruled out.** Our unchanged model on LeWM's frames: angle R^2 0.018 at 20k steps
(guessing level), as on our data.

**E53 (2026-12-08): no result.** The predictor-only run was stopped at 2k steps (the learner chose bisection); the cheap
half (changes 2-7 together) was killed by the OS for memory (exit 137) and froze the Mac. Swap must be freed before any run.

**E53 item 7 done (2026-12-08): SIGReg strength is a lead.** E48's model with LeWM's SIGReg (about our lam 12, was 0.1):
angle R^2 0.362 at 20k steps, rising steadily from -0.13 (controls stay at about 0); median angle error 33 deg (constant
guess 81). By the rule: in between. Cost: pusher R^2 0.77 (was 0.99). LeWM's released z: 0.875. One seed, 40 min.

**E53 items 8-9 (2026-12-08):** 40k passed its rule: angle R^2 0.657 linear, 0.85 MLP (median error 17 deg). Same-probe
check vs E48: pusher MLP 0.99 -> 0.86, T position 0.88 -> 0.96. **Planning still fails: 0% success, T only 6%.**

**Next: the learner's choice.** Proposed: train on to 80k (the learner wants to see further training), then find why
planning fails (predictor accuracy on the planner's moves first). Checkpoint: out/cache/pusht/e53_sigreg_40000_seed0.pt.
Machine: free memory >= 30%, watchdog at 15%.

**Waiting on:** the learner.
