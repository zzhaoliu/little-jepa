# Status (overwritten, never appended; last update 2026-11-25)

**World:** Push-T (world 3; docs/worlds/PUSH-T.md). Point mass and Two-Room are closed
(docs/milestones/).

**Current question:** why does our JEPA latent not encode the T's angle, when LeWM's does?
Without the angle no model can plan to a T pose (E46-E49: 0-6% success; BOARD 1F).

**Chosen path (learner, 2026-11-25):** understand LeWM completely, then reproduce its result from
its PRETRAINED Push-T model (no training), learning from the fresh clone `~/Projects/le-wm`.
- Step 1, done: their code read end to end (repo + stable-worldmodel + stable-pretraining) into
  docs/explainers/LEWM.md: structure and conventions, data, model, training step, SIGReg,
  planning, CEM, MPC, evaluation protocol, what the fresh repo needs on the M1 (section 8).
- On this Mac (2026-11-25): their model, their 43 GB dataset (with true states), an old working
  environment (`~/Projects/Archive/le-wm/.venv`), and a June run by the learner: 88% success.

**Next, the learner's choice:**
1. An environment for the fresh clone (installing packages: the learner's OK): Python 3.10,
   `stable-worldmodel[train,env]`, `transformers==4.57.6`, `hdf5plugin` (known fixes from GitHub,
   docs/explainers/LEWM.md sections 8 and 10); the `cuda` -> `mps` changes; then rerun their
   evaluation (about 4 min; 5 seeds about 20 min, since one run is ±5-6 points).
2. Probe the pretrained latent for the T angle on their frames (the paper says r 0.99).

**Waiting on:** the learner's read of docs/explainers/LEWM.md; the Modal account (not needed yet).

**Free disk on request:** `~/.stable-wm/pusht_expert_train.h5.zst` (13 GB, the compressed
download of the dataset already unpacked in `~/.stable_worldmodel/datasets/`).
