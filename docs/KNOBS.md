# Knobs: every setting of the agent, its value, and whether it was ever checked

Started 2026-11-20 (after E42, at the learner's request). Keep it current: when an experiment
checks a knob, update its row.

**How to read "checked":**
- **yes**: swept on the current setup (Two-Room, 48k world model).
- **old**: swept, but on an older setup (point mass, or the 3k world model, which E41 showed was
  under-trained). The finding may not hold now.
- **never**: the default was never questioned.

Tuning order (decided 2026-11-20, after the Deep Learning Tuning Playbook): training length and
learning rate first, then widths, then architecture.

## 0. Architecture choices (the family of each module, and the variant inside it)

Larger choices than the settings below: changing one changes what the module can learn easily.
"Tried" means an experiment ran it.

| module | now | other families (variants) | checked | note |
|---|---|---|---|---|
| encoder | MLP on raw pixels (2 frames + push), 1 hidden layer; **Push-T: CNN** (4 stride-2 convs, width x (1, 2, 4, 8), from 2026-11-22) | CNN (plain conv stack; ResNet); vision transformer (ViT, patches); a frozen pretrained encoder (DINO features, as DINO-WM) | **never** | A CNN shares weights across positions (translation equivariance): the same dot looks the same anywhere, which an MLP must learn per position. The most likely architecture gain at 32x32. |
| memory / time | stack of 2 frames + the push between them | recurrent state (RNN: GRU, LSTM; state-space models); more frames stacked; attention over a window of frames (transformer) | never | 2 frames give velocity; nothing in this world needs longer memory. Matters later (hidden state, occlusion, the arm). |
| predictor | MLP, z + push concatenated, 1 hidden layer | residual MLP (predicts the change in z); deeper MLP; push injected by FiLM (scales and shifts the hidden units) instead of concatenation; RNN cell; transformer over time steps (V-JEPA 2-AC style) | partly: ensemble of 5 MLPs (E24) | A residual predictor makes "nothing changes" the easy default. **Push-T bring-up (2026-11-23): residual MLP with history, z^_{t+1} = z_t + MLP(z_{t-1}, z_t, a_{t-1}, a_t), 2 hidden layers of 256 with LayerNorm + SiLU.** |
| latent shape (new row, 2026-11-23) | one vector per frame (D = 16) | a SPATIAL latent: keep the conv feature map (e.g. 8 x 8 cells, each a vector) and predict it with a convolution or attention over cells (DINO-WM predicts patch tokens with a ViT); object slots (one vector per object) with an interaction network | never | Evidence: DINO-WM on Push-T, a single global vector (DINO CLS) 0.44 success vs patch tokens 0.90. Contact is local; a global vector must learn geometry entangled. Changes SIGReg's use (per cell?). Candidate if the vector baseline's predictor is shown to be the limit. |
| latent target | the same encoder, with gradient (convention 9); collapse stopped by SIGReg | stop-gradient + slow EMA copy of the encoder (BYOL, I-JEPA, V-JEPA); VICReg terms | λ only (E1) | |
| prediction loss | MSE on z | smooth L1 / L1 (V-JEPA uses L1); cosine | never | |
| critic | MLP on [z, z_goal] concatenated, TD step rule | quasimetric head (QRL: **tried E36-E38**, parked); distance between two embeddings (symmetric, HILP-style); ensemble of critics | partly | |
| planner | CEM (sampling, refit to the best 10%) | MPPI (weights all samples by cost); gradient descent on the push sequence through the predictor; a learned policy (amortized: one forward pass instead of search); hierarchical (subgoals) | old (E4: CEM settings, oracle) | |

## 1. World model (encoder + predictor, JEPA training): Two-Room, two-frame stack

| knob | value | where | checked | finding |
|---|---|---|---|---|
| training steps | 48000 | `WM_STEPS`, jepa/agent.py | **yes** (E41, E42) | 3k under-trained; 12k 90.6, 24k 91.7, 48k 93.7. 10-push error may creep up after ~20k (one seed) |
| learning rate | 1e-3 | `Agent(lr=)` | **yes** (E42) | 1e-3 beats 3e-4 and 3e-3 |
| batch size | 256 | experiment scripts | never | |
| optimizer | Adam, no schedule, no weight decay | `Agent.train` | never | |
| training records | 30000 random records | `data_maker` | old (E15, point mass) | more data did not change errors at walls |
| data source | random states + random pushes | `data_maker` | partly (E26, E32: own episodes added) | play helped at 3k (77 -> 92.8); not rechecked at 48k |
| SIGReg weight λ | 1.0 | `Agent(lam=)` | old (E1, point mass, probe only) | 0 collapses, 10+ blurs position |
| SIGReg directions | 64 per step | `Agent(n_dirs=)` | never | |
| latent size D | 16 | experiment scripts | never (Push-T: D 192 with LeWM's projector being tested, 2026-11-23) | LeWM: saturates above ~184 on Push-T |
| encoder | MLP, 1 hidden layer of 256 | jepa/models/ | old (E41, at 3k) | 1024 changed nothing |
| predictor | MLP, 1 hidden layer of 128 | jepa/models/ | old (E41, at 3k) | 512 gave +11 reached at 3k; not rechecked at 48k |
| depth (layers) | 1 hidden layer each | jepa/models/ | never | |
| frames per observation | 2 (+ the push between them) | conventions | by argument (E1) | one frame can't show velocity |
| chained training steps | 1 (one-step loss) | `data_maker(n_pushes=2)` | old (E23, E23a, at 3k) | 10-step chain halved drift but did not reduce pins |
| ensemble | 1 predictor | | old (E24, at 3k) | 5 predictors: pins not reduced; removed a bad seed |
| image resolution | 32x32 | world | old (E16, point mass) | 64x64 better; kept 32 by choice (no score-chasing) |

## 2. Critic (TD rest recipe): Two-Room

| knob | value | where | checked | finding |
|---|---|---|---|---|
| recipe | TD step rule, rest goals | `train_td` | yes (E28-E39) | beats any-moment goals (E34) and QRL (E36-E38) |
| training steps | 20000 | `TD_STEPS` | old (E39, 3k world model) | near-goal ordering plateaus |
| width | 128 | `critic_net(hidden=)` | old (E38, 3k world model) | 64 and 256 the same |
| learning rate | 1e-3 | `train_td` | never | |
| batch | 1024 | `TD_BATCH` | never | |
| candidate pushes | 8 (stay + 7 random) | `TD_K` | never | |
| slow-copy period | every 400 steps | `TD_COPY_EVERY` | never | |
| walks | 3000 walks x 30 pushes | `walks_with_rests` | never | |
| rest chance / length | 0.15 / 3 zero pushes | `walks_with_rests`, `REST` | partly (E33 diagnosis) | |

## 3. Planner (CEM, model-predictive: replans every push, uses the first push): Two-Room

| knob | value | where | checked | finding |
|---|---|---|---|---|
| horizon | 10 pushes | `CEM(horizon=)` | **never** | |
| samples | 300 | `CEM(n_samples=)` | **yes** (E43, 48k) | 4x samples does not fix failures (E43: 39.5% vs 40.7% chance; E40 the same at 3k) |
| elites | 30 (10%) | `CEM(n_elites=)` | never | |
| refit rounds | 5 | `CEM(n_iters=)` | old (E4, oracle, point mass) | 10 rounds no better |
| start spread | 0.5 | `CEM(init_std=)` | old (E4, oracle) | 1.0 wasted samples on clipped pushes |
| minimum spread | 0.05 | `CEM(min_std=)` | never | |
| warm start | none (mean starts at 0 every push) | `CEM.__call__` | never | |
| cost over the horizon | critic at every imagined step, summed | `CEM` | old (E4) | final-step-only cost procrastinates |
| episode length | 40 pushes | eval scripts | never | |

## 4. Not knobs of the agent, but of the tests

| knob | value | note |
|---|---|---|
| tasks | 200 fixed Two-Room tasks | `make_tasks` |
| seeds | 5 | seed spread at 12k was 5.5 points: one seed can move a mean by 1-2 points |
| success | within 0.05 and speed < 0.05 at the end | `classify` |

## 5. Push-T (single-frame stack; from 2026-11-23, bring-up)

"Checked" here means: swept by the latent probe or the planning evaluation (E47-E49). No Push-T
knob has been checked with 5 seeds yet.

| knob | value | where | checked | finding |
|---|---|---|---|---|
| training steps | 10k-30k (bring-up 30k) | experiment scripts | partly (bring-up curve to 30k) | T angle absent at every checkpoint; LeWM: ~140k steps × 512 frames (10 epochs; GitHub #52), i.e. about 3x our 30k × 768 frames in frames seen |
| learning rate / clip | 3e-4, gradient norm 1 | `WorldModel(lr=, clip=)` | never | clipping fires only at the start |
| batch | 256 windows (768 latents per SIGReg) | experiment scripts | never | |
| latent size D | 16 (bring-up), 192 tried | `WorldModel(D=)` | partly (E48) | D 192 + LeWM's projector: angle still absent, z uses 5.5 of 192 dims |
| encoder head | "ln" (LayerNorm + SiLU) or "bn" (LeWM's BatchNorm + GELU) | `FrameEncoder(head=)` | partly (E48) | no change for the angle |
| encoder width | 16 (channels 16-32-64-128) | `WorldModel(width=)` | never | supervised, the same CNN learns the angle (R^2 0.97) |
| predictor | residual MLP, history 2, 2 x 256 | `HistPredictor` | partly (E47, E53 items 32-33) | learns contact only slowly; on true states uses the moves (E53 item 32); moves z-scored + embedded 2->768->192 (`HistEmbPredictor`): no planning gain, real/zero 0.89 vs 0.99 (E53 item 33) |
| SIGReg weight λ | 1 | `WorldModel(lam=)` | **yes** (E47, E53) | 0.1 collapses (3 dims), 10 loses the pusher (D 16). LeWM's form (`sigreg_kind="lewm"`, x batch size) at 0.09, batch 128, D 192 = our lam ~12: angle R^2 0.36 at 20k, 0.66 at 40k, 0.77 at 80k (levels off); pusher MLP 0.83 (E53 items 7-10) |
| SIGReg directions | 64 | `WorldModel(n_dirs=)` | never | LeWM: 1024 |
| frameskip | 1 | `WorldModel(fs=)` | **yes** (E49, E53 item 12) | 5: no angle (E49, lam 1); at LeWM's SIGReg strength, 5 is worse on every readout (T 39 vs 28 u, angle 18 vs 10 deg at 40k) |
| data | 30k exploration moves, 50% pokes | `data/push_t.py` `explore` | partly (E47, E49, E52) | 90% pokes, 5x data, turning pokes: no angle; LeWM's own frames (30k moves, `split_episodes`): no angle (E52) |
| resolution | 64x64 RGB | `PushTWorld(res=)` | never | LeWM: 224 px ViT |
| planner | CEM 300 x 30 rounds, top 30, horizon 25 moves, execute 5, budget 50 | `planning/cem.py` `cem_history`, `evaluation/push_t.py` | never | LeWM's protocol |
