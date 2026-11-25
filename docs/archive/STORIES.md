# User stories: who calls what, when, and why

> Archived 2026-11-24: the point-mass user stories (2026-10-29), frozen. The current design: docs/ARCHITECTURE.md.

Each story is one journey through the system. If a method appears in no story, we don't need it.

## Story 1: Training day (simulated world). Who: me, running a script
1. I create a world: `world = PointMassWorld(res=32, ticks_per_act=5)`.
2. I want lots of varied examples fast, including corners, so I call
   `records = data_maker(world, 30000)`.
   Inside, data_maker uses the **sim face**: `sample_states` (random dots, any speed),
   `sample_actions` (random pushes), `step` x5 per push, `render`.
   Out come plain sequences: frames [A, B, C], pushes [p, q], states (answer key).
3. A loader serves batches. For each batch, `cut_observations` slices
   obs_now = (A, B) + p and obs_next = (B, C) + q.
4. `agent.train(loader, steps)`: encoder, predictor, MSE + λ·SIGReg. It never reads states.
5. I check: the loss log (and spread of z!), plus a linear probe on z using the states.

## Story 2: An episode (simulated world). Who: the agent, with me watching
1. I pick a goal: a picture of the dot at the target spot, `goal_frame = world.render(goal_state)`.
2. `frames = world.reset(1)`: the world secretly places the dot (still), returns [F0, F0].
   `agent.reset()`: the agent forgets its last push (zeros) and its old goal.
   `agent.receive_goal(goal_frame)`: the agent receives the order; remembers only z_goal.
3. Loop (look before you think):
   - `agent.observe(frames)`: encode (frames + last push) -> z_now.
   - stop if the third party says so (out of steps, or me): this order always wins.
   - stop if `agent.arrived()`: the agent's own judgment (latent distance to goal < 0.1).
   - `action = agent.plan()`: the planner imagines with the predictor, returns the FIRST
     push. The agent remembers it for its next observation.
   - `frames = world.respond(action)`: the world holds the push for 5 ticks using its own
     hidden state, returns [last frame, new frame].
4. Scoring (me, not the agent): `world.true_state()` vs goal_state, real distance.
   Repeat for 20 goals -> "x / 20 reached".

## Story 3: Is it the planner or the world model? Who: me, diagnosing
No agent at all: just put the pieces together in a short loop (proposed:
`run_oracle_episode(world, planner, goal_state)`):
  z = world.true_state() (torch), z_goal = goal_state with v = 0
  action = planner(z, z_goal, OraclePredictor(world), low, high)
  world.respond(action)   ... repeat, then score with true_state like story 2.
Same world, same CEM settings, same 20 goals as story 2. If the oracle fails too, the
planner/task is the problem; if only the learned agent fails, the encoder/predictor is.

## Story 4: Real SO-101 (later). Who: the agent, on its own
Same loop as story 2. The world is the real arm: `reset` = go to home pose,
`respond` = send motor command, wait, read camera. There is NO sim face: no `data_maker`,
no `true_state`. The agent collects its own data by exploring (`respond` with random
pushes), stores the same plain sequences, and trains the same way (story 1, steps 3-4).
