# LeWM, completely: how their code does it (2026-11-25)

Read from the source, not the paper:
- the repo `~/Projects/le-wm` (github lucas-maes/le-wm, commit 8edfeb3, cloned 2026-11-25);
- the two libraries it stands on, as installed in `~/Projects/Archive/le-wm/.venv`:
  stable-worldmodel 0.1.1 (`swm`) and stable-pretraining 0.1.7 (`spt`);
- the pretrained Push-T model and dataset in `~/.stable_worldmodel/`.

Purpose: absorb how they build things. Our own design appears only in section 9, briefly.
Every number below was read from code, config or files; "not checked" marks what wasn't.

Notation used throughout:
- B batch (episodes or clips); S action-plan samples (CEM); T time positions; D = 192 latent size.
- o_t frame at time t; a_t action block at t; z_t latent; ẑ_t predicted latent.
- "move" = one environment step (10 Hz). "block" = 5 moves (frameskip 5).

---

## 1. How the code is organised

### 1.1 Three layers, each with one job
1. **The repo (about 600 lines): only the contribution.** The model and its loss.
   - `jepa.py`: the `JEPA` model. Encode, predict, roll out, and the planning cost.
   - `module.py`: building blocks. SIGReg, the transformer blocks, the action embedder, the MLP,
     the predictor.
   - `train.py`: the loss function and the wiring (data, model, optimiser, trainer).
   - `eval.py`: the planning evaluation, mostly wiring of library parts.
   - `utils.py`: image preprocessing, column normalisers, the save-every-epoch callback.
   - `config/`: every setting, none in the code (1.3).
2. **stable-worldmodel (`swm`): everything about worlds and planning.** Environments (Push-T,
   Two-Room, Cube, Reacher, ...), datasets and their formats, solvers (CEM, iCEM, MPPI, gradient
   descent, ...), the MPC policy, the vectorised `World` with its evaluation loop, and loading
   and saving of models.
3. **stable-pretraining (`spt`): everything about training.** Backbones (`vit_hf` builds a
   Hugging Face ViT), data transforms, learning-rate schedulers, and `Module` / `Manager`
   wrappers around PyTorch Lightning (the training loop, devices, precision, checkpoints).

So the paper's code is small because it borrows what isn't new. A copy of the model also lives
in the library (`swm.wm.lewm.LeWM`, the same code as `jepa.JEPA` under another name), so a
trained model can be loaded and planned with without the repo.

### 1.2 One dictionary flows through everything
- Data, model and planner pass one `dict` (they call it `info`). Keys: `pixels`, `action`,
  `proprio`, `state`, and for planning `goal` (the goal image), `goal_state`, ...
- Each stage ADDS keys rather than returning new objects. `encode` adds `emb` and `act_emb`;
  `rollout` adds `predicted_emb`; `get_cost` adds `goal_emb`.
- A naming convention carries meaning: `goal_<x>` is the goal's version of `<x>`; `get_cost`
  strips the prefix to encode the goal with the same code as the observation.

### 1.3 Configuration by composition (Hydra)
- `config/train/lewm.yaml` lists defaults: `launcher: local`, `data: pusht`, `model: lewm`.
  Each points to a small file in a subfolder. Swapping a world is `python train.py data=tworoom`.
- `_target_: module.ARPredictor` names the class to build; `hydra.utils.instantiate(cfg.model)`
  builds the whole model from the config tree.
- Values are shared, not copied: `${embed_dim}`, `${history_size}`. Computed values:
  `num_steps: ${eval:'${num_preds} + ${history_size}'}`.
- `???` marks a value that must be filled at run time: the action encoder's `input_dim` is set in
  `train.py` from the data (frameskip × action size = 5 × 2 = 10).
- The config is saved next to the weights (`checkpoints/config.yaml`, and `config.json` beside
  `weights.pt`), so config + weights rebuild the model exactly.
- Planners are swappable the same way: `config/eval/solver/cem.yaml` or `adam.yaml`.

### 1.4 Interfaces ("protocols") instead of inheritance
- A model is plannable if it has `get_cost(info, action_candidates) -> cost (B, S)`. Any solver
  works with any such model.
- A solver has `configure(action_space, n_envs, config)` and `solve(info, init_action)`.
- A policy (`WorldModelPolicy`) wraps a solver plus the preprocessing; the `World` (many
  environments in parallel) calls `policy.get_action(info)`.

### 1.5 Small habits in the code
- Tensor shapes in docstrings and comments everywhere: `# (BS, HS, D)`.
- `einops.rearrange(x, "b t d -> (b t) d")`: reshapes written with named axes, so the intent is
  readable and wrong shapes fail loudly.
- Explicit seeds for every source of randomness: the train/val split and the loader
  (`torch.Generator().manual_seed(3072)`), the solver's own generator, the task sampler (seed 42).
- Each evaluation appends the full config and the results to one text file, and writes one video
  per episode (agent, dataset replay and goal side by side). Every number carries its settings.

---

## 2. The data

### 2.1 What the file holds (`pusht_expert_train.h5`, 43 GB, HDF5)
- 18,685 expert episodes, 49-246 moves long (median 123); 2,336,736 moves in all.
- Per move, as flat columns: `pixels` (224×224×3, compressed with an HDF5 plugin, so reading needs
  `import hdf5plugin`), `action` (2), `proprio` (pusher x, y, vx, vy), `state` (pusher x, y,
  T x, T y, T angle, pusher vx, vy), `episode_idx`, `step_idx`; plus `ep_offset` and `ep_len`
  per episode. Episodes are found by offset and length, not stored separately.
- **Actions are relative moves divided by 100**, like ours. Per part: mean ≈ 0, standard
  deviation 0.21 (21 world units), largest 2.04 (204 u). They are NOT limited to [-1, 1].
- **Every frame shows a fixed green goal T** (the standard Push-T target; the experts push the
  block onto it). It is part of the scene, the same in every frame.

### 2.2 One training sample (a "clip")
- `num_steps` = history 3 + predictions 1 = 4 time positions; `frameskip` = 5.
- A clip covers 4 × 5 = 20 consecutive moves of one episode, starting anywhere it fits.
  There are about 2.0 million such clips.
- Frames: every 5th, so 4 frames o_0, o_5, o_10, o_15 (call them positions t = 0..3).
- Actions: all 20 moves, reshaped to 4 blocks of 10 numbers: block t = the 5 moves (x, y each)
  that follow frame t. So a_t says what happens between o_t and o_{t+1}.
- Split: 90% train, 10% validation, by random clips (not by episode).

### 2.3 Normalisation at the edges
- Pixels: scaled to [0, 1], then normalised with ImageNet's mean and spread per colour channel,
  resized to 224 (they already are).
- Actions (and proprio, state, though the model doesn't use those): z-scored per column with the
  dataset's mean and standard deviation: a' = (a − mean) / std. The model only ever sees a'.
- At planning time the same statistics are refit (`sklearn` `StandardScaler`) and the planned
  action is mapped back (`inverse_transform`) just before it reaches the environment.

---

## 3. The model, part by part (18.04 M weights, counted from the pretrained file)

| part | weights | input -> output |
|---|---|---|
| encoder (ViT-tiny) | 5.50 M | image 3×224×224 -> CLS token, 192 |
| projector (MLP) | 0.80 M | 192 -> z, 192 |
| action encoder | 0.16 M | 10 (one block) -> 192 |
| predictor (transformer) | 10.79 M | 3 latents + 3 action embeddings -> 3 outputs, 192 each |
| pred_proj (MLP) | 0.80 M | 192 -> ẑ, 192 |

### 3.1 Encoder: a vision transformer (ViT-tiny, patch 14), built by `spt.backbone.utils.vit_hf`
1. Cut the 224×224 image into 16 × 16 = 256 patches of 14×14 pixels.
2. Each patch -> a vector of 192 (one linear map, written as a 14×14 convolution with stride 14).
3. Prepend one learned extra vector, the CLS token; add a learned position vector to each of the
   257 vectors.
4. 12 transformer layers (3 attention heads each): every vector can look at every other.
5. Keep only the CLS token's final vector (192 numbers). It is the image summary.
   (`output.last_hidden_state[:, 0]`.)
- Trained from scratch (`pretrained: false`).

### 3.2 Projector: z = P(CLS)
- MLP: Linear 192 -> 2048, **BatchNorm**, GELU, Linear 2048 -> 192. Nothing normalises z itself.
- z_t = P(E(o_t)) is the latent SIGReg shapes and the predictor works in.

### 3.3 Action encoder ("Embedder")
- A 1×1 convolution over time (= the same Linear 10 -> 10 at every time position), then
  Linear 10 -> 768, SiLU, Linear 768 -> 192. Output: one action embedding c_t per block.

### 3.4 Predictor: an autoregressive transformer with AdaLN-zero action conditioning
Input: the latents of the last 3 positions, x = (z_{t−2}, z_{t−1}, z_t), plus a learned position
vector each; the condition c = (c_{t−2}, c_{t−1}, c_t), the action embeddings.

1. **6 blocks**, each: attention (16 heads of 64, so 1024 numbers inside, projected back to 192),
   then an MLP (192 -> 2048 -> 192, GELU). Dropout 0.1.
2. **Causal attention**: position k sees only positions ≤ k. So the output at position k can use
   z up to time k and actions up to time k, never later ones.
3. **AdaLN-zero conditioning** (from diffusion transformers, DiT). From the action embedding of
   its own position, each block computes six vectors:
   (β₁, γ₁, α₁, β₂, γ₂, α₂) = Linear(SiLU(c_k)), each 192 long. Then, with LN a LayerNorm
   without its own scale or shift:
   - x ← x + α₁ ⊙ Attn( LN(x) ⊙ (1 + γ₁) + β₁ )
   - x ← x + α₂ ⊙ MLP( LN(x) ⊙ (1 + γ₂) + β₂ )
   (⊙ multiplies number by number.) The action decides how each layer scales (γ), shifts (β)
   and lets through (α, a "gate") its update.
4. **Zero initialisation**: that Linear starts at all zeros, so α = 0 and every block starts as
   the identity (x passes through unchanged). Training opens the gates as needed.
5. Final LayerNorm, then pred_proj (the same MLP shape as the projector, with BatchNorm).
- Output at position k is ẑ_{k+1}, the prediction of the NEXT latent.

---

## 4. One training step

For a batch of B = 128 clips, each with 4 frames and 4 action blocks:
1. Encode all 4 frames of every clip: z_0..z_3 (B, 4, 192). Embed the actions: c_0..c_3.
2. Predict from the first 3 positions: (ẑ_1, ẑ_2, ẑ_3) = Pred((z_0, z_1, z_2), (c_0, c_1, c_2)).
   Thanks to causal attention this is three predictions in one pass: ẑ_1 from position 0 only,
   ẑ_2 from 0-1, ẑ_3 from 0-2 ("teacher forcing": the inputs are real latents, never predicted).
3. Prediction loss: L_pred = mean over clips, the 3 positions and the 192 numbers of
   (ẑ_k − z_k)², k = 1..3. No stop-gradient: the gradient reaches the encoder through both sides.
4. SIGReg on z (section 4.1), separately for each of the 4 time positions, then averaged.
5. Loss: L = L_pred + λ · SIGReg, with λ = 0.09.
6. AdamW (learning rate 5e-5, weight decay 1e-3), gradients clipped at norm 1, bf16 mixed
   precision. Learning rate: linear warm-up, then cosine decay, stepped per epoch (schedule
   lengths are the library's defaults: not checked).
- Length (corrected 2026-11-26): the config says 100 epochs, but the owner says they **stopped
  after 10** (GitHub issue #52), and the paper reports 10. One epoch is about 1.8 M training clips
  / 128 = about 14 k steps, so the released model had about **140 k steps**, each seeing 512
  frames (128 clips × 4). (Changing the config to 10 "will likely need a different learning
  rate", the owner adds, because the schedule stretches over the planned epochs.)
- After every epoch the weights and the config are saved.

### 4.1 SIGReg exactly as coded (`module.SIGReg`)
Goal: make the cloud of latents {z_n} (n = 1..N, N = 128 at one time position) look like a
standard Gaussian in every direction.
1. Draw M = 1024 random directions u_m (unit vectors in 192-D), fresh every step.
2. Project: h_{n,m} = z_n · u_m (a number per latent and direction).
3. For each direction, the empirical characteristic function at t:
   φ̂_m(t) = (1/N) Σ_n e^{i t h_{n,m}} = (1/N) Σ_n cos(t h) + i (1/N) Σ_n sin(t h).
4. A standard Gaussian's is φ(t) = e^{−t²/2} (real).
5. Squared gap at t: |φ̂_m(t) − φ(t)|² = (mean cos − φ(t))² + (mean sin)².
6. Weighted integral over t from 0 to 3 (17 points, trapezoid rule), with weight w(t) = e^{−t²/2}:
   T_m = N ∫₀³ |φ̂_m(t) − φ(t)|² w(t) dt. (This is the Epps-Pulley test statistic; the factor N
   makes it comparable across batch sizes.)
7. SIGReg = mean over the 1024 directions (and the 4 time positions) of T_m.

---

## 5. Planning (model side: `JEPA.rollout`, `criterion`, `get_cost`)

Given: the current frame o_t, the goal frame o_g, and S = 300 candidate plans of H = 5 blocks
(each block 10 numbers, normalised).
1. Encode the current frame: z_t. Encode the goal frame: z_g. (One frame each: history 1.)
2. Roll out: ẑ_{t+1} = Pred(z_t; a_1). Then each next step uses the last up to 3 latents (real
   ones first, then its own predictions) and their action blocks, keeping the last output.
   After 5 blocks: ẑ_{t+5}, which is 25 moves ahead.
3. Cost of a plan: C = ‖ẑ_{t+5} − z_g‖², the squared distance of the LAST predicted latent to
   the goal latent, summed over the 192 numbers. Nothing else (no cost along the way).

## 6. The planner and the MPC loop (library side)

### 6.1 CEM (`swm.solver.CEMSolver`)
Per environment, a Gaussian over plans: mean μ (5 blocks × 10), spread σ (same shape).
1. Start: μ = 0, σ = 1 (`var_scale` 1.0; despite the name `var`, it is used as a standard
   deviation), in normalised action units: one dataset standard deviation per number.
2. 30 rounds of: sample 300 plans = μ + σ ⊙ noise; **plan 0 is replaced by μ itself**; cost all
   300; keep the best 30; μ ← their mean, σ ← their standard deviation.
3. No clipping of actions and no floor on σ.
4. Return μ.

### 6.2 MPC (`swm.policy.WorldModelPolicy`, `PlanConfig`)
- `horizon` 5 blocks, `receding_horizon` 5 blocks, `action_block` 5: plan 25 moves, then
  **execute all 25 before planning again**. In a 50-move budget that is 2 plans.
- `warm_start` (on): unexecuted plan steps seed the next plan's μ; with receding = horizon
  nothing is left over, so here it does nothing.
- Each planned block is unpacked into 5 moves, mapped back from normalised units, sent one by one.

## 7. The evaluation protocol (`eval.py`, `swm.World.evaluate`)
1. Tasks come from the **training** dataset (`pusht_expert_train`): 50 random rows (seed 42)
   whose episode has at least 25 more moves; the start = that row's state, the goal = the state
   25 moves later in the same episode; the goal image = that later frame.
2. 50 environments in parallel. Each is set exactly to its start state (`_set_state`), and its
   success test gets the goal state (`_set_goal_state`).
3. Success, checked after every move (and kept once reached; a solved environment stops):
   ‖(pusher x, y, T x, y) − goal's‖ < 20 u AND the T angle within 20 degrees (π/9).
4. Budget: 50 moves. Score: % of the 50 tasks solved.
- The learner's run (June 2026, M1 GPU): **88%**, 242 s. The paper reports 96% (3 seeds).

### 7.1 The Push-T world in the library
Same physics as gym-pusht (pymunk; PD gains 100 and 20; 10 ticks of 0.01 s per move; space
damping 0; mass 1; the doubled bar inertia; `body.friction = 1` set on the body, where pymunk
ignores it). Relative actions: target = pusher position + 100 × action, **not clipped** to the
table (the line is commented out). State setting puts the angle before the position.
Rendering: pygame at 512, resized to 224, the fixed green goal T drawn underneath.

---

## 8. Running the fresh repo on this Mac: what will need attention
1. No environment yet in `~/Projects/le-wm`. The README installs with `uv`
   (`uv pip install stable-worldmodel[train,env]`): the learner's OK needed. The newest library
   may differ from the 0.1.1 read here.
2. `cuda` is written in three places: `eval.py` (`model.to("cuda")`), and `device: "cuda"` in
   `config/eval/solver/cem.yaml` and `adam.yaml`. On the M1 these must become `mps`.
   Training: `accelerator: gpu` and `precision: bf16` in `config/train/lewm.yaml`.
3. `eval.py` sets `MUJOCO_GL=egl` (for the 3-D worlds; Linux only). Harmless for Push-T.
4. Data location: `$STABLEWM_HOME` if that variable is set, otherwise `~/.stable_worldmodel`
   (`DEFAULT_CACHE_DIR` in the library). Datasets go in its `datasets/` subfolder, named with
   their extension (`pusht_expert_train.h5`). The README's `~/.stable-wm` and "no extension"
   are from an older version (GitHub issue #103). `cache_dir: null` in the eval config means
   "use that default", not "no location".
5. The training data config names `pusht_expert_train.lance` (a newer format, introduced
   2026-05-14 and never distributed); the file here is `.h5`, so training needs
   `name: pusht_expert_train.h5`. Evaluation already uses the `.h5` file.
6. Model loading (corrected 2026-11-26; I first wrote it loads a pickled object, which is the
   OLD way): `eval.py` calls `swm.wm.utils.load_pretrained("pusht/lewm")`, which looks, under
   `~/.stable_worldmodel/checkpoints/`, for (a) a `.pt` file of that name, (b) a folder
   `pusht/lewm/` holding one `.pt` + `config.json`, (c) the Hugging Face cache folder
   `models--pusht--lewm/` (else downloads into it). On this Mac (b) has no `.pt`, so (c) is used:
   `models--pusht--lewm/weights.pt` + `config.json`. It builds the model from `config.json`
   (Hydra `_target_`s) and loads `weights.pt` into it.
   - `weights.pt`: a **state dict**, only the named tensors (loads with `weights_only=True`).
   - `config.json`: how to build the model the tensors belong to.
   - `lewm_object.ckpt`: the **whole model object pickled** (classes + tensors). The old format
     (README, the 404 Google Drive link, `swm.policy`'s older loader), made in June by
     `load_weights.py`. Not used by the current `eval.py`.
7. **Pin `transformers` below 5** (GitHub issue #80): the checkpoint was saved with the 4.x
   names of the ViT's weights; 5.x renamed them, so loading fails with hundreds of mismatched
   keys (#68, #95). `transformers==4.57.6` works (it is what the June environment has).
8. Install `hdf5plugin` too (#76): without it the HDF5 reader silently fails to register.
9. Seed-to-seed spread of the evaluation (#82): the same model over 5 seeds × 50 episodes:
   80, 84, 88, 92, 96%. So one 50-episode run is ±5-6 points.

## 9. Against our design (brief)
| | LeWM | ours (Push-T bring-up) |
|---|---|---|
| data | expert episodes, goal-directed | object-directed exploration |
| image | 224 px, ViT, CLS | 64 px, CNN, flatten |
| predictor | causal transformer, history 3, AdaLN-zero actions | residual MLP, history 2, concatenated actions |
| loss positions | 3 per clip (teacher forcing) | 1 per window |
| SIGReg | per time position, 1024 directions, ×N, t in [0, 3] | pooled, 64 directions |
| training | ~140 k steps × 512 frames, AdamW 5e-5, bf16 | 10-30 k steps × 768 frames, Adam 3e-4, fp32 |
| planning | plan 25, execute 25, 2 plans | plan 25, execute 5, 10 plans |
| tasks | from the training episodes | from held-out exploration |

## 10. Known problems reported on GitHub (read 2026-11-26; issues are other users' reports)
- README out of sync with the code (#103): paths, extensions, wandb block, checkpoint names.
- Training crashes at start: the scheduler gets no warm-up / max steps (PR #16, open).
- SIGReg as coded is single-GPU: multi-GPU training hurts planning (#24, owner).
- Evaluation tasks come from the training set (#21 owner, #111); a DINO-WM author says DINO-WM
  used a held-out set, contrary to the owner's reply. A held-out check on Two-Room: 82.5% vs
  86-87% (#90).
- Off-by-one in task sampling (#77); MUJOCO_GL=egl breaks Cube/Reacher on macOS (#81).
- Reproductions: 90% on Apple MPS with transformers 4.57.6 (#80); 95-98% on CUDA (#13, #62);
  re-training reached only 56-60% on Push-T for two users (#24): training is the fragile part.
- The owner answered issues until about April; most since May are unanswered; fixes sit in open
  community PRs.

## 11. Time units, one planning step, and where the 4 minutes go (rewritten 2026-11-27)

### 11.1 Three time units (the source of most confusion)
| unit | symbol | what it is | real time |
|---|---|---|---|
| physics tick | | one pymunk step of 0.01 s | 0.01 s |
| **move** | k | one environment step: one action a_k ∈ R² (relative move / 100), held for 10 ticks; one frame o_k after it | 0.1 s |
| **block** | b | 5 consecutive moves (frameskip 5): moves 5b ... 5b+4 | 0.5 s |

- Action block: A_b = (a_{5b}, a_{5b+1}, ..., a_{5b+4}) ∈ R^10 (5 moves × 2 numbers).
- Latent: z_b = E(o_{5b}) ∈ R^192: one latent per block, from every 5th frame.
- **The predictor works in blocks.** One call: ẑ_{b+1} = f(z_{b−2}, z_{b−1}, z_b ; A_{b−2}, A_{b−1}, A_b).
  Between its newest input z_b and its output ẑ_{b+1} lie exactly 5 moves, A_b (10 numbers).
  The two older latents come paired with their own blocks, so the window holds at most
  3 latents and 3 blocks = 15 moves = 30 action numbers (1.5 s of history).
- **Why 3:** `history_size: 3` in the config, a chosen setting (DINO-WM uses 3 for Push-T too), not
  derived from anything. The predictor's learned position vectors have length 3, so 3 is also a
  hard limit of the trained model. Three latents 0.5 s apart let it infer the speed and its change.
  Never ablated by us.

### 11.2 One training sample
20 consecutive moves k = 0..19 → frames o_0, o_5, o_10, o_15 → z_0, z_1, z_2, z_3; blocks A_0..A_3.
One pass of the causal predictor on (z_0, z_1, z_2; A_0, A_1, A_2) gives three outputs:
ẑ_1 (from z_0, A_0), ẑ_2 (from z_0..z_1, A_0..A_1), ẑ_3 (from z_0..z_2, A_0..A_2); loss against z_1, z_2, z_3.

### 11.3 One plan (made at move k₀; z_0 = E(o_{k₀}), z_g = E(goal image))
A plan is 5 blocks P = (A_0, ..., A_4): 25 moves, 50 numbers. Imagining one plan = 5 calls:

| call | latents in the window | blocks in the window | output | moves ahead of k₀ |
|---|---|---|---|---|
| 1 | z_0 | A_0 | ẑ_1 | 5 |
| 2 | z_0, ẑ_1 | A_0, A_1 | ẑ_2 | 10 |
| 3 | z_0, ẑ_1, ẑ_2 | A_0..A_2 | ẑ_3 | 15 |
| 4 | ẑ_1, ẑ_2, ẑ_3 | A_1..A_3 | ẑ_4 | 20 |
| 5 | ẑ_2, ẑ_3, ẑ_4 | A_2..A_4 | ẑ_5 | 25 |

- Only ONE real frame enters (planning history = 1); the window fills with its own predictions.
- Cost(P) = ‖ẑ_5 − z_g‖² (192 numbers). The goal image is from 25 moves after the start, so
  ẑ_5 and z_g refer to the same moment.
- CEM: 300 plans per round × 30 rounds = 9,000 imagined plans = 45,000 predictor calls.
- The best plan's 25 moves are all executed (moves k₀ .. k₀+24), then a new plan is made.

### 11.4 One evaluation (one seed), in order, with measured times (M1 GPU)
Measured alone: one CEM round (300 plans) 132 ms, of which 51 ms re-encode the same two images
(done in all 30 rounds); one move of all 50 worlds (physics + render) 73 ms.
1. Setup: load the model; read the dataset's action/proprio/state columns (2.3 M rows) to fit
   the normalisers; build 50 worlds.
2. Pick 50 start rows. Per task, rows s..s+25 are read: start = state at s; goal = state at s+25
   (success test) and the STORED image at s+25 (goal picture). The stored actions are unused.
3. Set each world to its start state; from here frames are rendered live.
4. Move 0: plan for world 1, then world 2, ... world 50 (each 30 × 132 ms ≈ 4 s; ≈ 200 s in all).
   Nothing moves meanwhile.
5. Moves 0-24: all 50 worlds step together, one move per step (25 × 73 ms ≈ 2 s). Success is
   checked after every move; a solved world stops.
6. Move 25: unsolved worlds plan again (≈ 4 s each); moves 25-49 (≈ 2 s).
7. Write videos and results. Total ≈ 250 s per seed; 5 seeds one after another ≈ 21 min.

### 11.5 Arithmetic (counted with PyTorch's FLOP counter)
- Encoding one image: 2.8 GFLOP. One CEM round: 89 GFLOP (84 of it the predictor).
- **One plan: 2.7 TFLOP** (2.5 without the redundant re-encoding). The M1 does it in 4 s:
  about 0.67 TFLOP/s achieved.
- Cost of a plan ∝ samples × rounds × calls per plan × predictor size × tokens per call:
  300 × 30 × 5 × 10.8 M weights × ≤ 3 tokens. The single token per frame (a global vector) is
  what keeps this small.

## 12. Not checked yet
- The warm-up and cosine lengths (library defaults).
- Whether the newest stable-worldmodel changes any of the above.
- How many worlds replan at move 25 (the count of "CEM solve time" lines would say).
- (Answered 2026-11-27, E50 part 2: yes, linear R^2 0.914 on z, 0.961 on CLS.)
