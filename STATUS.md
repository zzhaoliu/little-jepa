# Status (overwritten, never appended; last update 2026-11-27)

**World:** Push-T (world 3; docs/worlds/PUSH-T.md). Point mass and Two-Room are closed
(docs/milestones/).

**Current question:** why does our JEPA latent not encode the T's angle, when LeWM's does?
Running as E50, the time-boxed dead-end check (docs/experiments/PUSH-T.md).

**Done (E50):**

- Part 1: LeWM reproduced on the M1 from the released model (fresh official clone
  `~/Projects/le-wm`, branch `mac-local`, changes and why in its LOCAL-CHANGES.md): **87.6%**
  over 5 seeds (82-92), about 4 min per seed (timeline: docs/explainers/LEWM.md section 11).
- Part 2: its latent **does** encode the T angle (linear probe on z: R^2 0.914; on CLS 0.961;
  random weights 0.11). So the method can learn it; the gap is in our setup.

**Open points raised by the learner (2026-11-27):**

- Their evaluation (and the probe's frames) come from the TRAINING episodes. A held-out
  evaluation is needed. Their Push-T data is DINO-WM's: human demonstrations from Diffusion
  Policy replayed with unspecified noise, so it cannot be regenerated exactly. Options: DINO-WM's
  own validation split (to check: does it exist, its size), or our own held-out start/goal pairs
  made in their world.

**Held-out evaluation, option (a) (chosen 2026-11-27):** DINO-WM's Push-T data has separate
`train/` and `val/` folders and DINO-WM plans on `val` (their code). It is one file,
`pusht_noise.zip`, 2.79 GB on osf.io. Waiting on the learner's OK to download; then check whether
LeWM's 18,685 training episodes include the val episodes, and evaluate on those not included.
Fallback (b): our own start/goal pairs (design in the 2026-11-27 reply).

**Then:** the bisection from LeWM toward our setup (E50 item 3.2).

**Waiting on:** the learner; the Modal account (not needed yet).
