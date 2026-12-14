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

**Lead (item 34, inconclusive by its rule, consistent):** the predictor uses the moves only when the latent holds the
pusher. Bring-up (SIGReg ~12x weaker, D 16): pusher 9.6 u, moves used 20x, planning 30%, no angle. E53 setting: pusher
40-67 u (worse with training), moves ignored, planning 5-10%, angle present. SIGReg strength looks like the trade.

**Next (the learner chooses):** a causal test, one knob: SIGReg strength at the E53 setting (e.g. lam 1 / 3 / 12 in our
units), reading pusher error, move ratio, angle and planning (Pod, ~30 min); or option 2 (freeze encoder, train predictor).

**Cloud:** RunPod, `docs/CLOUD-GPU.md` (new: "How to work on the Pod"). No Pod up.
