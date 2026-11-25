# Contracts

> Archived 2026-11-24: the point-mass conventions (2026-10-29), frozen. Still true for the two-frame stack; Push-T changed the observation to one frame (docs/ARCHITECTURE.md).

Every function's inputs and outputs: name, shape, dtype. N = batch size.

## Conventions
1. **Batch-first, always.** Every input and output has N in front, even for one item:
   one dot is (1, 4), not (4,). Convert a single item with `x[None]` (free, no copy).
   (Fixed settings like `action_low` are not data, so they have no N.)
2. **One agent step = one action held for k world ticks**, then a new observation.
   k is a world setting (`ticks_per_act`, start with 5), never a raw 5 in code.
3. **Observation = n frames, k ticks apart, oldest first**: shape (N, n, 32, 32).
   n = 2, PLUS the previous action (N, 2). Why: 2 frames only give AVERAGE velocity over
   the k ticks (verified: two dots, same 2 pictures, v_now +0.34 vs -0.05); the last push
   fixes that, and the agent knows it for free. Cheaper than a 3rd frame.
4. **Numbers are float32** (half the memory of numpy's float64; what torch/MPS use).
   Pixels are 0..1. 10k observations x 2 frames x 32x32 = ~82 MB.
5. **Render settings are world settings**, set once when the world is created
   (e.g. `PointMassWorld(res=32, blob_px=1)`), not passed to `render` each call.
   How a world draws (Gaussian blob, lines, walls) is that world's business; only the
   output shape (N, res, res) is shared, and the encoder depends on it.
   Never change the look after training (verified: a pixel->x,y net trained on blob_px=1
   has error 0.001; on blob_px=3 the error is 2.2, outside the 0..1 world).
6. **Train like you use it.** The world returns frames only (like a real camera); the
   agent builds its own observation = (frames, the action it just sent).
7. **Store plain sequences, cut observations at load time.** A record holds each frame
   once, in time order; the loader slices overlapping observations out of it
   (frames [A,B,C] -> obs_now (A,B), obs_next (B,C)). Written with n and the record length
   as parameters, never fixed indices. Assumes: frame spacing inside an observation =
   one agent step (k ticks). A test checks obs_next's first frame == obs_now's last frame.
8. **One numpy/torch boundary, at the agent's door.** World + data = numpy. Brain
   (encoder, predictor, planner) = torch only. The Agent's public methods take numpy and
   return numpy, converting inside (`to_brain`: numpy -> torch float32 on device;
   `to_world`: torch -> numpy). Code outside the agent never touches torch, so quick
   tests and plots can't forget a conversion. (Verified failure without it: numpy on an
   MPS tensor -> TypeError "can't convert mps:0 device type tensor to numpy".)
9. **Training: gradients flow through BOTH encoder branches (no stop-grad).** SIGReg is the
   only anti-collapse mechanism. loss = MSE(predictor(z_now, push), z_target) + λ·SIGReg.
   A near-zero MSE alone means nothing: always also log the spread of z (verified: toy run
   with λ = 0 -> loss 0.000008 while z collapsed to a constant).
   **λ starts at 1** (measured, 1 seed, 3000 steps, `experiments/point_mass/lam_sweep.py`; probe R²):
   λ=0: x .04 | λ=0.1: x .06 | λ=1: x .98 y .98 vx .94 vy .88 | λ=10: x .90 y .80 | λ=1e4: x .32 y .10
10. **Inside the agent everything stays torch; only its public methods convert.**
11. **Look before you think.** Each step: third-party stop (max steps, a human) first,
    then the agent's own `arrived()`, and only then `plan()`. No compute wasted on a push
    that won't be sent.
12. **Agent methods are named from the agent's point of view**, so usage reads as a story:
    `agent.reset()`, `agent.receive_goal()`, `agent.observe()`, `agent.judge_distance()`,
    `agent.arrived()`, `agent.plan()`, `agent.train()`.
13. **Don't store what you can derive.** The agent remembers only `last_push`, `z_goal`,
    `z_now`; `judge_distance()` and `arrived()` compute from them every time, so they can
    never disagree with their sources, and reset() has less to clear.
- (more being decided, one at a time)

## World (point mass): class `PointMassWorld`, all below are methods
| method | inputs | outputs | notes |
|---|---|---|---|
| `PointMassWorld(res=32, blob_px=1, ticks_per_act=5, friction=0.8, dt=0.1, seed=0)` | settings; seed = the world's own dice | a world | settings fixed for its whole life (convention 5) |
| `action_low`, `action_high` | (attributes) | (2,) each, float32: [-1, -1], [1, 1] | the box, for the planner |
| **sim face** | | | |
| `step(state, action)` | state (N, 4) [x, y, vx, vy]; action (N, 2) [ax, ay] | next_state (N, 4) | ONE tick |
| `render(state)` | state (N, 4) | frames (N, res, res), 0..1 | Gaussian blob; sd = blob_px/(res-1) |
| `sample_states(n)` | n (int) | state (n, 4), only valid states | world-specific ranges |
| `sample_actions(n)` | n (int) | action (n, 2), within the box | |
| **body face** (keeps a hidden state inside, like a real arm) | | | |
| `reset(n=1, start=None)` | n (int); optional start states (n, 4) for fixed eval tasks | frames (n, 2, res, res): same frame twice | starts still (v = 0); agent pairs it with a zero action |
| `respond(action)` | action (N, 2) | frames (N, 2, res, res): [before, after k ticks] | holds action k ticks; "before" = the last frame it returned (remembered, like a camera); frames only |
| `true_state()` | (none) | state (N, 4) | sim only, answer key; the state at the moment of the newest frame ("after"). Changed only by reset and respond; the 4 in-between ticks are not kept. The agent never calls it |

All numpy float32.

## Data
| function | inputs | outputs | notes |
|---|---|---|---|
| `data_maker(world, n_records, n_pushes=2)` | a sim world; n_records (int); n_pushes P | frames (N, P+1, res, res); pushes (N, P, 2); states (N, P+1, 4) | sim only: sample state, render A, hold p k ticks, render B, hold q k ticks, render C, ... P = 2: one prediction step; P = K+1: a chain of K steps |
| `cut_observations(frames, pushes)` | one batch of records | obs_now, obs_next: frames (N, 2, res, res) + action (N, 2) each; push (N, 2) | plumbing, Claude writes |
| `batches(frames, pushes, batch_size)` | records (numpy) | endless iterator of (frames (B, 3, res, res), pushes (B, 2, 2)) | the loader; no states passed in: training never sees them |

## Brain
| function | inputs | outputs | notes |
|---|---|---|---|
| `encoder(frames, prev_action)` | frames (N, 2, res, res); prev_action (N, 2); torch | z (N, D) torch | D = latent size = 16 (a knob to sweep later) |
| `predictor(z, push)` | z (N, D); push (N, 2) = action held for the next k ticks; torch | z_next (N, D) torch | never sees frames; trained so z_next ≈ encoder(obs_next) |
| `sigreg(z, dirs)` | z (N, D); dirs (D, M) random unit directions, fresh each step; torch | scalar torch: 0 when z looks like an isotropic Gaussian | my own `my_sigreg.py` (copied in) may be reused |
| `planner(z_now, z_goal, predictor, action_low, action_high)` | z_now, z_goal (N, D); predictor; action box (2,) each; torch | first action (N, 2) torch, inside the box | runs under no_grad; settings fixed at creation, e.g. `CEM(horizon, n_samples, n_elites, n_iters, init_std=0.5, min_std, cost=None)`; cost(z, z_goal) -> (M,), default squared latent distance |

## Cost (`jepa/planning/costs.py + critics.py`; torch float32, batch-first)
| Name | In | Out | Notes |
|---|---|---|---|
| term `(z, z_goal)` | z (M, D), z_goal (M, D) | (M,) | when `term.uses_push` is False |
| term `(z, z_goal, push)` | + push (M, 2) | (M,) | when `term.uses_push` is True; CEM checks the flag |
| `LatentDistance`, `Learned(net)`, `Effort`, `Total((w, term), ...)` | | | the terms so far |
| `critic_net()` | | net: (N, 32) -> (N, 1) | (z_here, z_goal) concatenated -> pushes to go |
| `encode_goals(world, enc, states, pushes, rest=3)` | states (W, T+1, 4), pushes (W, T, 2) numpy | z (W, T, D), zg (W, T, D), gw, gt | goal moments = after `rest` zero pushes |
| `train_hindsight(world, enc, walks, ...)` | walks = (states, pushes) | critic net | counted labels j - i (E13) |
| `train_td(world, enc, predictor, walks, ...)` | + predictor | critic net | step rule (E28); slow copy only makes targets |

## Agent (public methods take and return numpy; torch stays inside)
| method | inputs | outputs | notes |
|---|---|---|---|
| `Agent(encoder, predictor, planner, action_low, action_high, lam=1, n_dirs=64, lr=1e-3, arrive_dist=0.1, device)` | parts; action box (numpy) | an agent | any part swappable later; `to_brain` / `to_world` are the only door |
| `agent.reset(n=1)` | n (int) | (none) | new episode: last push = zeros; goal and last observation forgotten |
| `agent.receive_goal(goal_frame)` | goal_frame (N, res, res) numpy | (none) | RECEIVE THE ORDER: encode once ("there, still" = goal_frame twice + zero push); remembers ONLY z_goal, not the picture. Forgotten by reset() and train(): give the order again |
| `agent.observe(frames)` | frames (N, 2, res, res) numpy | (none) | LOOK: encode now |
| `agent.judge_distance()` | (none) | (N,) numpy | JUDGE: latent distance now vs goal; belief, not truth; also for calibrating arrive_dist |
| `agent.arrived()` | (none) | (N,) numpy bool | own judgment: distance < `arrive_dist` (0.1, calibrate later); checked BEFORE planning |
| `agent.plan()` | (none) | push (N, 2) numpy | THINK: planner on the observed z; arrived dots get 0; remembers ONLY this last push |
| `agent.train(batches, steps, verbose=True, print_every=200)` | iterator from `batches` (numpy) | loss log (dict of lists) | loss = MSE + λ·SIGReg; logs spread of z. Chain length read from the records: P pushes -> the predictor rolls K = P-1 steps on its own outputs, MSE averaged over every step |
