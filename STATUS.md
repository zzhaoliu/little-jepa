# Status (overwritten, never appended; last update 2026-12-10)

**World:** Push-T (world 3; docs/worlds/PUSH-T.md). Point mass and Two-Room are closed (docs/milestones/).

**Goal now:** our own encoder + predictor planning Push-T near LeWM's level. Benchmark: 20 LeWM tasks, LeWM's planner
(ported, `jepa/planning/cem_lewm.py`); LeWM's own model 70%, perfect physics + true distance 90%.

**Where each part stands (E53, docs/experiments/PUSH-T.md items 21-33):**
1. **Planner: fixed.** LeWM's loop ported, bit-identical (item 29).
2. **Encoder: good enough to steer** with true futures (90%, items 28, 30), but it reads the pusher only to ~36 u.
3. **Predictor: the bottleneck.** Our MLP ignores the moves in the learned latent (real/zero error 0.99), though on the
   true state it learns them easily (item 32). Feeding the moves LeWM's way (z-scored + embedded) does not fix it: 0.89,
   planning 10% = control (item 33).
4. **LeWM's predictor recipe with our encoder (item 31):** uses the moves, but the encoder loses the T; 10%.

**Lead (open):** the predictor may ignore the moves because our latent barely holds the pusher, which is what a move
changes first (36 u vs ~50 u per move; item 31's encoder held it to 16-20 u and its predictor used the moves).

**Next (the learner chooses):** test the lead (e.g. the move-usage check against pusher precision across our saved
checkpoints, no training); option 2, freeze the encoder and train a predictor on top; audit of the joint training step.

**Cloud:** RunPod, `docs/CLOUD-GPU.md` (new: "How to work on the Pod"). No Pod up.
