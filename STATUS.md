# Status (overwritten, never appended; last update 2026-11-30)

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

**Running: E51, why does LeWM fail?** (the learner's bottom-up order, docs/experiments/PUSH-T.md E51).
- Step 1 done: all 1,260 runs recorded (out/e51_footprints). 18 outcomes differ from E50 part 3 (simulator start noise,
  not the planner).
- Step 2 done: probes (z reads the T angle to 2 deg, T position to 6-7 u, pusher to 11-13 u, medians), timing (300
  simulated candidates about 2 s).
- Step 3 stage 0 done: failures are near misses; the predictor on planner-chosen moves (contact) is the suspect, encoder and
  cost are not. Stage 1 (25 min) or the first swap: the learner's choice.

**Then:** the bisection from LeWM toward our setup (E50 item 3.2).

**Waiting on:** the learner (review step 1-2, then step 3); the Modal account (not needed yet).
