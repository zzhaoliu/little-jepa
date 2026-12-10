# Status (overwritten, never appended; last update 2026-12-10)

**World:** Push-T (world 3; docs/worlds/PUSH-T.md). Point mass and Two-Room are closed (docs/milestones/).

**Goal now:** our own encoder + predictor planning Push-T near LeWM's level. Benchmark: 20 LeWM tasks, LeWM's planner
(ported, `jepa/planning/cem_lewm.py`); LeWM's own model 70%, perfect physics + true distance 90%.

**Where each part stands (E53, docs/experiments/PUSH-T.md items 21-31):**
1. **Planner: fixed.** Ours got 30% with perfect physics where LeWM's gets 90% (items 20-21); LeWM's loop is ported,
   bit-identical (item 29).
2. **Encoder: good enough to steer.** With true futures our 64 px encoder's latent distance plans at 90% (an untrained
   one ~7%) (items 28, 30). At 224 px it is far more precise (angle 3.9 vs 9.5 deg) but planning does not need it yet.
3. **Predictor: the bottleneck.** Our HistPredictor ignores the moves (error with zero moves = with real moves), so it
   cannot imagine a push: 5% planning (items 30-31).
4. **LeWM's predictor recipe with our encoder (item 31):** the predictor uses the moves, but the encoder keeps the pusher
   and loses the T; 10% at 100k (best 30% at 224 px, 25k, then falling). Moves and pixels were not normalised as LeWM's.

**Step 0 (item 32):** on the TRUE state our MLP predictor learns the moves (pusher 1.2 u vs 19.5 u with zero moves): the data
path and loop are fine; the failure is in the jointly learned latent. Open: audit of the joint step against LeWM's
(two normalisation gaps found 2026-12-10).

**Next (the learner chooses):** option 1, fix how the moves reach our HistPredictor (proposal in chat 2026-12-10); a
line-by-line audit of our training step against le-wm/train.py.

**Cloud:** RunPod, `docs/CLOUD-GPU.md`. Nothing running; no Pod up.
