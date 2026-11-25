# Architecture (the design as it is now; updated 2026-11-24)

The first version, accepted 2026-10-28 in the learner's words, is kept in
docs/archive/ARCHITECTURE-2026-10.md (with docs/archive/CONTRACTS.md and docs/archive/STORIES.md, the point-mass
conventions). The principles below still come from it.

## 1. Principles (from the first version, still in force)
1. **World and agent are separate objects.** A world has a body face (`reset() -> frames`,
   `respond(action) -> frames`: what a real robot gives) and, in simulation, a sim face
   (`step`/`act`, `render`, `sample_states`, `sample_actions`, `true_state`). Everything special
   about a world (dynamics, constraints, look, valid ranges) stays inside its class.
2. **Training reads only frames and actions**, so it works unchanged on a real arm. True states
   are the answer key: probes, scoring and swap tests only.
3. **Parts are swappable** (encoder, predictor, planner, cost) and don't know each other; the
   agent or the evaluation loop wires them.
4. **Batch-first, float32**; numpy on the world side, torch on the brain side.
5. **The oracle swap:** any learned part can be replaced by the truth (true physics, a critic on
   the true state) to locate a failure (PLAYBOOK 1.4).

## 2. Two stacks
The point-mass worlds and Push-T use different model designs. Both stay: the first reproduces
closed results; new work uses the second.

| | two-frame stack (point mass, Two-Room; E1-E45) | single-frame stack (Push-T; from E46) |
|---|---|---|
| observation | o = (2 frames, the push between them) | one frame o_t |
| encoder | `Encoder`: MLP on 32x32 pixels -> z (D = 16) | `FrameEncoder`: 4 conv blocks (GroupNorm, SiLU) + head -> z_t (D 16 or 192) |
| predictor | `Predictor`: z_{t+1} = MLP(z_t, a_t) | `HistPredictor`: z^_{t+1} = z_t + MLP(z_{t-1}, z_t, a_{t-1}, a_t) |
| loss | (1/D)‖P - z_{t+1}‖² + λ·SIGReg | the same; optional frameskip (one step = fs moves) |
| trainer | `Agent.train` | `WorldModel.step` (logs gradients, clipping, z spread) |
| planner | `CEM`: cost summed over imagined steps, any cost term | `cem_history`: cost ‖ẑ_{t+H} − z_goal‖² on the last latent (LeWM) |
| cost | latent distance, or a learned critic (TD, QRL) on (z, z_goal) | latent distance to the goal image |
| evaluation | `evaluation/reaching.py`: 200 fixed tasks, reached / still / pinned | `evaluation/push_t.py`: 50 tasks, goal 25 moves ahead, DINO-WM success and T-only |

Why the single-frame stack (E46): with the push as an encoder input, the encoder made z a
function of the push and ignored the images. The rule: what the predictor receives must not
enter the encoder (PLAYBOOK 4.1).

## 3. Code map
```
jepa/worlds/      point_mass.py, two_room.py (subclasses point_mass), push_t.py (pymunk, gym-pusht physics)
jepa/data/        random_walks.py (data_maker, walks_with_rests: any sim world with step())
                  push_t.py (object-directed explorer, training windows, coverage report)
jepa/models/      sigreg.py, encoders.py, predictors.py, world_model.py (WorldModel, latent_shape)
jepa/planning/    cem.py (CEM, cem_history), costs.py (cost terms), critics.py (critic nets + trainers)
jepa/agent.py     Agent: the two-frame stack's agent (observe, plan, train)
jepa/evaluation/  reaching.py (point mass, Two-Room), push_t.py
jepa/tools/       diagnostics.py (WorldModelReport, probes, rank tests), viewer.py (episode player)
```

## 4. Contracts that matter across stacks
- Planner: given z now, z goal (already encoded), the predictor (to imagine), and the action
  box; the cost is given at creation. Search method and sampling stay inside the planner.
- A cost term: `term(z (M, D), z_goal (M, D)[, push]) -> (M,)`, flag `uses_push`.
- Push-T actions are relative moves in world units, stored / 100 so each part is in [-1, 1].
