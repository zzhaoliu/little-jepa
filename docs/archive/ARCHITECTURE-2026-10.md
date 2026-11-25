# Architecture (accepted 2026-10-28, in my words)

> Archived 2026-11-24: the first architecture, accepted 2026-10-28 in the learner's words, frozen. The design now: docs/ARCHITECTURE.md.

## Objects
- **World**: an object. Swappable: point mass, 2-joint arm, real SO-101 (lerobot).
  - body face (every world): `reset() -> frames`, `respond(action) -> frames`
  - simulator face (sim worlds only): `step(state, action)`, `render(state)`,
    `sample_states(n)`, `sample_actions(n)`
  - rule: everything special (dynamics, constraints, kinematics, look, valid ranges,
    sizes) stays inside the world
  - valid ranges live in METHODS (`sample_states`, `sample_actions`), not in range
    attributes: some constraints aren't boxes (maze walls, wrapping angles)
  - sim worlds run the true dynamics in the background so the agent gets the real
    next frame, like physics does for the real arm
- **Agent**: an object, with a body in some World.
  - "brain" = the agent. It is GIVEN its parts at init, and can swap any of them later:
    - **encoder**: pictures -> z. Swappable, e.g. a pretrained encoder (frozen, or finetuned)
    - **predictor**: (z, action) -> next z. Usually trained jointly with the encoder,
      but decoupled: can be finetuned alone on a frozen encoder
    - **planner**: (z now, z goal) -> action. Swappable (CEM/MPC today, something from
      a paper tomorrow, maybe a trained policy later)
    - **cost** (`jepa/planning/costs.py + critics.py`, added 2026-11-17): (imagined z, z goal [, push]) -> how bad,
      per imagined step. Fixed terms (IC: push effort; later safety) + learned terms (TC: critics,
      with their trainers and their data from walks or own episodes). Swappable and summable.
  - the parts don't know about each other or the agent; the agent wires them together
  - **planner is handed**: z now, z goal (already encoded by the agent), the predictor
    (to imagine), and the world's action limits (to sample only allowed actions).
    The cost is handed to the planner at creation (amended 2026-11-17: it was inside the
    planner). Sampling distribution and search method stay inside the planner.
  - agent's jobs: train the weights it is allowed to train, plan, act, collect data
  - real world: explores via the body face, collects its own data, improves progressively

## Data
- Two sources, same dataset format:
  - **explore** (any world): the agent acts and records what it sees
  - **data_maker(world, n)** (sim only): ONE shared function for all sim worlds. Fast,
    samples random states, never loses corners. Assumes nothing about sizes or ranges;
    asks the world.
- One record = frames + actions (always) + states (optional, sim only)
  - training reads ONLY frames + actions, so it works unchanged on the real arm
  - states are the answer key: probes and scoring only
- Dataset sits outside the agent; a dataloader feeds batches (a large dataset must not crash memory)

## Planned diagnostic: oracle planner (proposed by me)
- Same planner, but handed a TRUE predictor (wraps world.step; "z" = true state) instead
  of the learned one. Its score is the best this planner can do.
- oracle fails -> planner/task problem. oracle passes, learned fails -> world-model problem.
- Possible only because the planner is swappable and only receives a predictor.

## Open
(none)

## Decided
- planner gets z, not frames: the agent encodes (planner stays encoder-agnostic; goal encoded once)
- action limits are a box from the world: `action_low`, `action_high` (motors have simple limits; CEM needs the box to shape its sampling)
- planner contract: `planner(z_now, z_goal, predictor, action_low, action_high) -> action`
