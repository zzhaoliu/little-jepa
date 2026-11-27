# Status (overwritten, never appended; last update 2026-11-27)

**World:** Push-T (world 3; docs/worlds/PUSH-T.md). Point mass and Two-Room are closed
(docs/milestones/).

**Current question:** why does our JEPA latent not encode the T's angle, when LeWM's does?
Running as E50, the time-boxed dead-end check (docs/experiments/PUSH-T.md): a gap of our setup,
or a limit of the method?

**Done:**
- LeWM's code read end to end: docs/explainers/LEWM.md (with the GitHub issues, section 10).
- E50 part 1: LeWM reproduced on the M1 from the released model, fresh official clone
  (`~/Projects/le-wm`, branch `mac-local`, changes and why in its LOCAL-CHANGES.md):
  **87.6%** over 5 seeds (82-92), 4 min per seed.

**Next (E50 part 2):** probe the released model's latent for the T angle (rule in E50: linear
probe R^2 >= 0.9 on held-out frames). Then bisect from LeWM toward our setup.

**Waiting on:** the learner's go for part 2; the Modal account (not needed yet).

**Free disk on request:** `~/.stable-wm/` (12 GB: the compressed dataset download and the Cube
model) and the old `~/Projects/Archive/le-wm/` environment, now replaced by the fresh clone.
