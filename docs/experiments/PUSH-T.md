# Experiments: Push-T (build log, E46-)

Template: README.md. World: docs/worlds/PUSH-T.md.

## Index (added 2026-12-14; a finding aid, the entries below are the record)

Line links are refreshed by `.venv/bin/python docs/experiments/reindex.py` after an entry is added.

| entry | question | verdict | line |
|---|---|---|---|
| Build log | Build the world, data, viewer and evaluation; first single-frame model | Works; first model reads the pusher and T position, not the T angle; plans 2% | [60](#L60) |
| E46 | Does the first world model describe the world? | No: the encoder ignored the images (its CNN units were dead) | [119](#L119) |
| E47 | Is the missing angle due to SIGReg weight or too little contact? | Neither, at 10k steps. An MLP learns the contact physics from true states, slowly | [167](#L167) |
| E48 | Is our latent too small? | No: 192 numbers instead of 16, still no angle (SIGReg was later found ~120x weaker than LeWM's: E53 item 6) | [215](#L215) |
| E49 | Frameskip 5, turning exploration, 5x data? | None brings the angle; the turning data did not turn the T more, so that stays untested | [241](#L241) |
| E50 | Is the method a dead end? Run LeWM's released model | It plans: 87.6% (paper 96%). Angle is in its latent. Seen vs unseen demos (88 vs 82%): inconclusive | [274](#L274) |
| E51 | Which part makes LeWM fail? | Suspect: the predictor, on the plans the search picks. Paused, no swap run | [440](#L440) |
| E52 | Is the training data why our latent lacks the angle? | Ruled out at 30k moves and 20k steps | [535](#L535) |
| E53 | Does LeWM's predictor bring the angle in? (grew into 34 items, below) | Closed 2026-12-14 | [582](#L582) |

E53, item by item (24-27 are cloud tools, kept here because old entries don't move):

| entry | question | verdict | line |
|---|---|---|---|
| E53.1 | Port LeWM's predictor (plan) | Plan only | [584](#L584) |
| E53.2 | The rule (plan) | Plan only | [590](#L590) |
| E53.3 | First run, stopped at 2k steps | No result | [592](#L592) |
| E53.4 | Change six LeWM settings together (plan) | Never run (item 5) | [593](#L593) |
| E53.5 | That run: killed for memory | No result | [600](#L600) |
| E53.6 | How strong is LeWM's SIGReg in our units? | Its 0.09 acts like our lam ~12 | [602](#L602) |
| E53.7 | LeWM's SIGReg strength, 20k steps | Angle appears (R² 0.36) for the first time; in between by the rule | [613](#L613) |
| E53.8 | Same, to 40k steps | Angle R² 0.66: passes; the pusher gets less precise | [643](#L643) |
| E53.9 | Does that model plan? Same probe for all models | Plans 0% in our faulty planner (item 21), despite the angle | [658](#L658) |
| E53.10 | To 80k steps; predictor check; lower learning rate | Angle levels off at 0.77; plans 0-2% in our faulty planner | [678](#L678) |
| E53.11 | How precise is our latent next to LeWM's? | T and angle ~4x less precise than LeWM's | [716](#L716) |
| E53.12 | Frameskip 5; low learning rate for longer | Frameskip 5 is worse; no slow gain | [736](#L736) |
| E53.13 | Pictures: how far from success are we? | At its best moment a median run is still 6x outside the success line (in our old planner) | [764](#L764) |
| E53.14 | LeWM's predictor, our optimiser | Fails the rule: T and angle worse than our predictor's | [781](#L781) |
| E53.15 | Does the latent cost order states like the true distance? | Not implicated, for LeWM's cost either | [800](#L800) |
| E53.16 | Swap in the simulator: search, predictor or cost? | Predictor is the main gap; ran in our faulty planner (item 21), so read with item 28 | [819](#L819) |
| E53.17 | Does the predictor's error grow over 25 moves? | Wrong already at 5 moves, and it grows | [840](#L840) |
| E53.18 | LeWM's predictor, LeWM's optimiser (setup) | Result in item 23 | [861](#L861) |
| E53.19 | Is our planner's move size the problem? | Not the main cause (35% to 40%) | [864](#L864) |
| E53.20 | True physics and distance on LeWM's own tasks | 30% vs LeWM's 70%: something in our planner is wrong | [883](#L883) |
| E53.21 | LeWM's planner with true physics and distance | 90%: **our planning loop was at fault**; our planning results before this item are understated | [894](#L894) |
| E53.22 | Our models in LeWM's planner | Bring-up 30%, E53 100k 10%, LeWM 70% | [908](#L908) |
| E53.23 | Result of item 18, and planning with it | Fails; plans 0% (item 14's model: 10%) | [926](#L926) |
| E53.24 | Cloud GPU smoke test | Passes: 7.7x the Mac | [950](#L950) |
| E53.25 | Cloud run tools on a real Pod | Watcher and early stop pass; self-stop works | [979](#L979) |
| E53.26 | Pod self-stop timing | Results get home before the stop | [1000](#L1000) |
| E53.27 | ViT speed on the cheap card | LeWM's encoder: 0.773 s per step | [1018](#L1018) |
| E53.28 | Image size 64 vs 224 px, 20k steps | 224 px is more precise; with true futures 64 px already plans 90% | [1034](#L1034) |
| E53.29 | Port LeWM's planner | Identical to the original | [1072](#L1072) |
| E53.30 | Image size at 40k; is the encoder-only test too easy? | Image size not shown to matter for planning (5% vs 5%); the test is not too easy | [1077](#L1077) |
| E53.31 | Our CNN + LeWM's predictor recipe, 100k steps | Does not work (10%): uses the moves, loses the T | [1092](#L1092) |
| E53.32 | Can our loop teach our predictor the moves, on true states? | Yes: the data path and loop are fine | [1145](#L1145) |
| E53.33 | Feed the moves in as LeWM does | Moves still not used (ratio 0.89); plans 10%, same as control | [1162](#L1162) |
| E53.34 | Does the predictor use the moves where the latent holds the pusher? | Inconclusive | [1200](#L1200) |

## Build log (2026-11-21 to 2026-11-23: world, data, viewer, bring-up, planning evaluation)

- 2026-11-21: `jepa/worlds/push_t.py` (the world: gym-pusht's physics through pymunk; our renderer, 64 x
  64, 2 channels, 4x supersampled; relative actions up to 100 px; DINO-WM's success test; the
  coverage test). `tests/test_push_t.py`: matches gym-pusht step by step over 240 actions with
  contact (to 1e-6), T stops when untouched, render areas within 3%, coverage equal to gym's.
  - Found and fixed: pymunk rotates a body about its centre of mass, so gym-pusht's state-setting
    order (position, then angle) shifts the T when the angle isn't 0. Episodes keep gym's order
    for parity; act() sets the angle first, so it lands exactly.
  - act() from a fresh space vs a persistent episode: identical without contact, about 0.3 px
    apart with contact (pymunk's solver caches).
  - Speeds: render 840 frames/s; act 8,500 moves/s; episodes with rendering 850 moves/s.
- `jepa/data/push_t.py`: object-directed explorer + coverage report. 100 episodes x 50 moves:
  the T moves in 49% of moves (random moves: 6%); all 8 outline edges get pushed; the T visits
  98% of the table (random: 59%); median T displacement per episode 171 px (random: 1 px).
- `jepa/tools/viewer.py`: the episode viewer (HTML; play, step, slider, the agent's own view,
  optional plans and values). First page: `out/pusht_explore_viewer.html`.
- 2026-11-22: pusher target clipped to the table (bug: it left the table in 3.6% of states;
  the pusher is kinematic, walls don't stop it). Explorer stores the move the world applied.
- RGB frames (decided): the benchmark's colours, 3 channels; masks kept as an option.
- `CNNEncoder` (jepa/models/): 2 frames stacked (6 channels), 4 convolutions halving the image
  (64 -> 4) with width x (1, 2, 4, 8) channels, then the push and an MLP to z.
  `push_t_data.windows`: training batches cut from trajectories (moves / 100).
- **Compute benchmark** (`experiments/compute/profile_cnn.py`, `out/profile_cnn.txt`; batch 256):

  | encoder                 | M1 CPU (1 / 4 threads) | M1 GPU | M1 GPU, half precision          |
  | ----------------------- | ---------------------- | ------ | ------------------------------- |
  | width 16 (0.7M params)  | 640 / 590 ms per step  | 150 ms | 68 ms (48k steps: about 55 min) |
  | width 32 (1.75M params) | 1,440 / 1,380 ms       | 250 ms | 152 ms (about 2 h)              |

  The M1 CPU is no use for this network. The M1 GPU with half precision makes one world model
  in about an hour (width 16), one at a time. A 5-seed experiment: about 5 h before planning.

- 2026-11-23: **bring-up baseline** (`jepa/models/world_model.py`, `experiments/push_t/pusht_bringup.py`; E46 diagnosis):
  single-frame encoder z*t = E(o_t) (GroupNorm + SiLU conv blocks, no norm on z), residual
  predictor z^*{t+1} = z*t + MLP(z*{t-1}, z*t, a*{t-1}, a_t), Adam 3e-4, clip 1, full precision,
  lam 1, batch 256 windows (768 latents per SIGReg). New checks: `latent_shape` (dimensions used;
  SIGReg / noise floor), units never active per conv layer, gradient sizes, clip rate.
  - 3k steps (7.5 min): overfit one batch OK (x556); training healthy (clip only at the start;
    never-active units 33/8/0/0%, E46 68/97/100/95% dead); SIGReg 40x -> 9.6x its floor;
    frames matter (shuffling moves z by 1.35 spreads); z uses 9.3 of 16 dimensions.
  - Probe (held-out, linear / MLP R^2): T position 0.85-0.86 / 0.87-0.89; pusher position
    0.19-0.26 / 0.66-0.74; **T angle about 0**; e_10 still 0.8-1.0.
  - **30k steps (76 min):** training healthy throughout (clip 0%, SIGReg 3.9x its floor, z uses
    9.5 of 16 dimensions, 2.3x a Gaussian's on held-out frames); e_1 0.007, e_10 0.15.
    Probe (held-out MLP R^2): pusher position 0.97-0.98, T position 0.81-0.84 (flat from 5k on),
    **T angle negative at every checkpoint (5k-30k)**: no angle information at all.
  - **Where is the angle lost?** Probing each level: conv features (2048 numbers) T position 0.91,
    angle -0.01 / -0.04 (also cos 2a, sin 2a about 0: not a 180-degree confusion); head hidden and z
    the same. The CNN never learned it. Supervised, the same CNN does (R^2 0.97). So: not capacity,
    not compression into z, not training length: **the objective gives no reason to encode it.**
- 2026-11-23: **planning evaluation** (`jepa/evaluation/push_t.py`, `experiments/push_t/pusht_eval.py`; LeWM's
  protocol): 50 tasks from held-out exploration trajectories (seed 4242), goal 25 moves after the
  start, start not already a success (between start and goal the T moves a median 103 u and turns
  39 degrees); MPC + CEM (300 x 30 rounds, top 30, horizon 25, execute 5, budget 50), cost
  ||z^\_{t+25} - E(o_goal)||^2. 44 s per evaluation on the M1.
  - **Bring-up model (30k steps, D 16): 2% success (DINO-WM test), 16% T only**; the T ends a
    median 43 u and 26 degrees from its goal.

## E46. Push-T, first world model: the encoder ignores the images (look, seed 0, 2026-11-22) `experiments/push_t/pusht_wm_curve.py`

1. **What was run.** The first Push-T world model: 30k moves of object-directed exploration
   (the T moves in 51% of moves; all 8 edges pushed; the T visits the whole table), CNN encoder
   width 16 (2 frames + the previous move -> z, D 16), predictor 256, M1 GPU in half precision,
   early stopping (patience 6, a checkpoint every 2000 steps). Held out: 400 separate 11-move
   trajectories.
2. **The curve looked excellent:** best at step 20k (stopped at 32k, 50 min). Held-out one-step
   error / var(z) 0.0002-0.0007; 10-move error / var(z) 0.0004-0.0009 (Two-Room: about 0.1).
3. **Too good to be true, so checked:**
   - Linear probe z -> true state on held-out records: pusher velocity R^2 0.996-0.997, but
     pusher position about 0, T position 0.07-0.09, T angle about 0. A 2 x 256 MLP probe: the same.
   - **Intervention: set the previous move to zero -> z is exactly constant** (std 0.000 in every
     dimension). The encoder ignores the frames completely. 16 dimensions of z are explained by
     the previous move alone with R^2 0.12-0.99.
4. **Mechanism (the shortcut):** the encoder sees the previous move; the target z of the next
   moment is then a function of the next move; the predictor is GIVEN the next move. So "z = f(move)"
   is perfectly predictable without looking at anything. SIGReg is satisfied by spreading
   functions of a 2D move over 16 dimensions. Pusher velocity is readable only because it follows
   from the moves.
   - Why not in the earlier worlds (same structure)? Not tested. A guess: with an MLP on raw
     pixels, position features were easy to pick up; a CNN from scratch takes longer to learn
     from images, and the move shortcut was found first.
5. **Lesson: a low prediction error does not mean the latent describes the world.** The learning
   curve cannot see this. Added to `jepa/tools/diagnostics.py`: `input_sensitivity` (z with the move
   zeroed, z with the frames shuffled; needs no true state) and `state_probe` (linear and MLP
   readout of the true state; simulation only). Both run on every world model from now on.
6. **Why the frames were ignored (checked 2026-11-23, after the learner's questions):**
   - **The CNN path was dead.** Share of conv units that never fire on 400 held-out inputs, layer
     by layer: 68% / 97% / **100%** / 95%. The final conv features are constant (std across inputs
     0.0000), so no image information can reach z. With ReLU, no normalisation, lr 1e-3 and half
     precision without loss scaling, units died, and the move was the only input left.
   - **The architecture CAN carry position:** the same CNN trained supervised (frames + move ->
     true state, lr 3e-4, full precision, 3k steps) reaches held-out R^2 0.96 for the T position
     (error 23 u, about 3 pixels), 0.96-0.97 for the angle (error 7 degrees), 0.99 for pusher
     velocity, 0.70 for pusher position (still rising). Strided convolutions don't lose position.
   - **SIGReg saw the problem, at this batch size:** its value on a true Gaussian sample is 0.008
     (batch 128), 0.002 (512), 0.0005 (2048). E46's z scored about 0.06, 30x the noise floor at its
     batch (512 latents); a random 2-D sheet in 16-D scores about 0.10. So the regulariser flagged
     a low-dimensional z, but with the image path dead nothing could fix it.
7. **Proposed next step (for the learner):** a bring-up baseline built from standard practice,
   each choice checked, before any one-change experiment (there is no working baseline in this
   world yet): single-frame encoder (no move input: the shortcut becomes impossible by
   construction), predictor with a short history for velocity, normalised conv blocks with SiLU,
   no normalisation on z, lr 3e-4, gradient clipping, full precision until half precision is shown
   to match, and training checks (dead units, gradient norms, SIGReg vs its noise floor,
   input_sensitivity, state_probe).

## E47. Why is the T angle missing? SIGReg weight, contact data, and an MLP on true states (looks, seed 0, 2026-11-23) `experiments/push_t/pusht_angle.py`, `experiments/push_t/pusht_predictor_states.py`

1. **Problem** (bring-up, docs/worlds/PUSH-T.md section 11): the single-frame JEPA encodes the pusher
   (R^2 0.98) and the T position (0.82) but not the T angle, at any level of the encoder, through
   30k steps; supervised, the same CNN learns it (0.97). Explanation offered (not tested): the
   prediction loss doesn't need the angle (the pusher is kinematic, its motion doesn't depend on the
   T; the angle only matters for how the T moves under contact), and SIGReg doesn't care which
   quantities fill z.
2. **One-change looks** (10k steps each, angle error from an MLP probe of (cos, sin); about 90
   degrees = no information):

   | variant                                      | angle error            | T position R^2 | pusher position R^2 | e_10 | dimensions used                      |
   | -------------------------------------------- | ---------------------- | -------------- | ------------------- | ---- | ------------------------------------ |
   | baseline lam 1 (30k run)                     | none at any checkpoint | 0.81-0.84      | 0.97-0.98           | 0.15 | 9.5                                  |
   | lam 0.1                                      | 90 deg                 | 0.87-0.89      | 0.56-0.59           | 0.26 | 4.3 (at 5k: 3.0, e_10 112: collapse) |
   | lam 10                                       | 74 deg                 | 0.88           | 0.34-0.43           | 1.16 | 11.1                                 |
   | 90% pokes (T moves in 61% of moves, was 51%) | 88 deg                 | 0.84           | 0.99                | 0.20 | 8.6                                  |
   - **Neither the SIGReg weight nor more contact data brings the angle in.**
   - lam 0.1 collapses early (as E1 on the point mass); lam 10 keeps more dimensions but loses the
     pusher and long-horizon prediction (e_10 1.16). lam 1 stays the best of the three.
   - More pokes raised T motion only from 51% to 61% of moves; a stronger contact share was not
     tested.

3. **Predictor representability: the same residual MLP on TRUE states** (x = pusher xy, velocity,
   T xy, cos a, sin a; trained on the 30k moves; held-out 400 trajectories):

   | training               | T position, 10 moves, where the T moved | T angle, 10 moves         | pusher, 10 moves |
   | ---------------------- | --------------------------------------- | ------------------------- | ---------------- |
   | 20k steps, width 256   | 64 u (worse than "T stays", 51 u)       | 25.7 deg ("T stays" 19.7) | 14 u             |
   | 100k steps, width 256  | 29 u                                    | 11.1 deg                  | 9.7 u            |
   | 100k steps, width 1024 | 27 u                                    | 10.7 deg                  | 5.2 u            |
   - An MLP CAN learn Push-T's contact dynamics from perfect states, but slowly (training length
     matters far more than width) and not precisely: after one step, on moves where the T moved,
     8 u error vs 14 u for "T stays"; after 10 moves 27 u, above the 20 u success tolerance.

4. **Conclusion.**
   - The missing angle is not fixed by the regulariser's weight or by more contact data at this
     scale. The candidates left change what the encoder is asked to do: (c) masked prediction
     inside each frame (I-JEPA / V-JEPA: filling in hidden parts of the T needs its shape),
     (d) a spatial latent (the T's footprint across cells is its orientation; DINO-WM: patch tokens
     0.90 vs a single vector 0.44 on Push-T), (e) a task signal into the encoder (the critic's
     gradient: rating T poses needs the angle).
   - Contact dynamics are the hard part even with perfect states: an MLP needs long training and
     stays imprecise. A predictor with a locality bias (convolution or attention over a spatial
     latent) is the natural candidate here too.
   - Next (learner's choice): read DINO-WM, PLDM, I-JEPA/V-JEPA and LeJEPA before building (d)
     and/or (c); in particular how SIGReg applies to spatial latents.

## E48. LeWM's latent (D 192, BatchNorm projector, 1024 directions, lam 0.1) and the first planning evaluation (looks, seed 0, 2026-11-23) `experiments/push_t/pusht_angle.py lewm_latent`, `experiments/push_t/pusht_eval.py`

1. **Question** (after reading LeWM, whose latent encodes the T angle, MLP probe r 0.990): is our
   latent too small? LeWM uses D = 192 and finds performance saturating only above ~184; ours was
   16, inherited from the point mass and never checked.
2. **Change (one, "LeWM's latent"):** D 192; encoder head Linear -> BatchNorm(2048) -> GELU ->
   Linear (LeWM's projector); SIGReg with 1024 directions, lam 0.1. Everything else as the bring-up
   (64 px CNN, history-2 residual MLP predictor, 30k exploration moves, 10k steps).
3. **Planning evaluation built** (`jepa/evaluation/push_t.py`, LeWM's protocol: 50 held-out tasks, goal 25
   moves after the start, start not already a success; MPC + CEM 300 x 30 rounds, top 30, horizon
   25, execute 5, budget 50; cost on the last imagined latent vs E(goal frame)).
4. **Results:**

   | model                           | angle error (probe) | T position R^2 | pusher position R^2 | e_10 | dims used  | success (DINO-WM test) | T only |
   | ------------------------------- | ------------------- | -------------- | ------------------- | ---- | ---------- | ---------------------- | ------ |
   | bring-up, D 16, 30k steps       | none                | 0.81-0.82      | 0.97-0.98           | 0.15 | 9.5 of 16  | 2%                     | 16%    |
   | LeWM's latent, D 192, 10k steps | 88 deg (none)       | 0.86-0.87      | 0.99                | 0.08 | 5.5 of 192 | 2%                     | 12%    |
   - **The latent size is not the cause.** With D 192 the angle is still absent, and z uses only
     5.5 dimensions (SIGReg about 20x its floor): a bigger space was not filled.
   - Planning fails either way (the T ends a median 43-60 u and 26-31 degrees from the goal):
     without the angle, goals that need turning can't be planned.

5. **LeWM differences still untested:** data (20,000 expert episodes, about 3.9M frames, the T
   pushed and turned on purpose, vs our 30k exploration moves where a moved T turns a median 3.5
   degrees), frameskip 5, a transformer predictor with AdaLN, ViT at 224 px, training length.

## E49. Overnight: frameskip 5, turning exploration, 5x data, and all three together (looks, seed 0, 2026-11-23/24) `experiments/push_t/pusht_angle.py fs5|turn|data150k|combo`

1. **Question:** E48 left the LeWM differences in data and prediction step. Each is one change from
   the bring-up model (D 16, lam 1, 10k steps), then all together (20k steps).
2. **Results** (angle error from an MLP probe of (cos, sin): about 90 degrees = no information;
   planning: the same 50 tasks for every model, LeWM's protocol, success latched / T only):

   | variant                            | T turns when moved (median) | angle error | T position R^2    | pusher R^2 | e_10            | dims used  | success | T only |
   | ---------------------------------- | --------------------------- | ----------- | ----------------- | ---------- | --------------- | ---------- | ------- | ------ |
   | bring-up (30k steps), re-evaluated | 3.5 deg                     | none        | 0.81-0.82         | 0.97-0.98  | 0.15            | 9.5        | 2%      | 16%    |
   | LeWM's latent (E48), re-evaluated  | 3.5 deg                     | 88 deg      | 0.86-0.87         | 0.99       | 0.08            | 5.5 of 192 | 0%      | 12%    |
   | A: frameskip 5                     | 3.5 deg                     | 87 deg      | 0.84-0.85         | 0.98-0.99  | 0.57 (50 moves) | 8.2        | 2%      | 16%    |
   | C: turning exploration             | **3.7 deg**                 | 88 deg      | 0.82-0.86         | 0.98       | 0.26            | 11.1       | 2%      | 10%    |
   | B: 150k moves (5x)                 | 3.5 deg                     | 89 deg      | 0.84-0.86         | 0.99       | 0.10            | 9.1        | 0%      | 2%     |
   | all three, 20k steps               | 3.7 deg                     | 90 deg      | **-0.20 to 0.10** | 1.00       | 0.05 (50 moves) | 7.5        | 6%      | 14%    |

3. **What it shows:**
   - **None brings the angle in.** Together with E47-E48: not the SIGReg weight, not the contact
     share, not the latent size, not frameskip, not 5x more of the same data.
   - **Test C did not test what it meant to:** the turning explorer did NOT make the T turn more
     (3.7 vs 3.5 degrees per moved step). Aiming at far points along the inward normal is not
     enough to apply torque at our push depths. So "purposeful rotation in the data" is still
     untested.
   - **All three together lost the T position too** (R^2 about 0): the encoder kept only the
     pusher (R^2 1.00), whose motion fills the predictable variance. More frames per prediction and
     more data made the "pusher only" solution even more attractive.
   - **No model can plan** (0-6% success; T only 2-16%; differences of one or two tasks out of 50).
4. **What is left from LeWM's recipe:** purposeful data (experts pushing and turning the T toward
   goals), much longer training (LeWM: 10-100 epochs of about 3.9M frames at batch 128, roughly
   0.3M-3M steps; ours 10k-30k), a transformer predictor with AdaLN, a ViT at 224 px.
5. **Method lesson:** check that a data intervention changed the property it targets before
   reading the result (C).

## E50. Dead-end check: is the missing T angle a gap of our setup, or a limit of the method? (drafted 2026-11-26; time box: about 2 weeks; runs after the learner's study of LeWM)

1.  **Problem seen** (E46-E49, BOARD 1F): our JEPA latent never encodes the T angle (0-6%
    planning success). The same CNN learns the angle supervised (R^2 0.97): not capacity. LeWM
    (JEPA + SIGReg) does encode it (r 0.99). Worry (the learner, 2026-11-26): is the method only
    working with task-specific help, so the path is a dead end?
2.  **Candidate causes**, the differences between LeWM and us:
    - (D) data: purposeful (expert) rotation vs our explorer (3.5 degrees per moved step);
    - (T) training length: about 100x longer;
    - (A) architecture: 224 px ViT, transformer predictor with AdaLN;
    - (O) objective: nothing in ours rewards features the actions change; an action-aware term
      (inverse dynamics: predict the move from z_t, z_t+1) would.
3.  **Test, in order (each one change, seed 0 looks first, 5 seeds for any rule):**
    1. Reproduce: LeWM's pretrained model on their protocol (target: their reported success
       within a few points) and probe its latent for the angle (target r >= 0.95).
    2. Bisect from LeWM toward our setup, one difference at a time, probing the angle each time:
       their data -> our data (D); their length -> ours (T); their architecture -> ours (A).
    3. On our setup: add an inverse-dynamics term (O), alone.
4.  **Decision rule, set before running** (angle "learned" = linear probe R^2 >= 0.9 on held-out
    frames):
    - **CONTINUE WITH CONFIDENCE** if at least one GENERAL change makes our model learn the
      angle: different data collected without task knowledge (curious or purposeful-random
      turning), longer training at an affordable cost (<= about 20 GPU-hours rented), or the
      inverse-dynamics term. General = it would apply unchanged to another world and task.
    - **RECONSIDER THE PATH** if only task-specific help works (e.g. angle-specific losses,
      hand-made features, expert demonstrations as the only source).
    - **COST CHECK** whatever the outcome: record the compute and data each fix needs, against
      what the learner can afford.
5.  **What was done, part 1 (2026-11-27): reproduce LeWM's planning result.** Fresh clone of the
    official repo (`~/Projects/le-wm`, branch `mac-local`; every local change and why in its
    `LOCAL-CHANGES.md`: device cuda -> mps, data name .lance -> .h5, pinned environment with
    transformers 4.57.6 and hdf5plugin). Released Push-T model, their `eval.py` unchanged
    otherwise: CEM 300 x 30, plan 25 moves and execute 25, 50 tasks from the training episodes,
    budget 50. Seeds 42, 1234, 3072, 7, 99 (those of GitHub issue #82). M1 GPU, about 4 min per
    seed. Rule (set before running): reproduced if the 5-seed mean is within 88 +- 5 (issue #82's
    mean on the same seeds); below 83: look first.
6.  **Result, part 1:** 92, 82, 90, 84, 90% -> **mean 87.6%** (issue #82, CUDA: 88, 84, 96, 92,
    80 -> 88%; paper 96%; the learner's June run of seed 42: 88%, so MPS runs are not
    bit-identical at a fixed seed).
7.  **Conclusion, part 1:** reproduced. Their model plans on this Mac. Correction to item 2 (T):
    the released model trained 10 epochs, about 140k steps x 512 frames, about 3x the frames our
    30k-step models saw, not 100x (owner, GitHub #52). Next: part 2, probe its latent for the angle.
    5b. **What was done, part 2 (2026-11-27): probe the released latent for the T angle.**
    `experiments/push_t/lewm_angle_probe.py` (run with LeWM's environment). 10,004 frames: every
    5th frame of 400 random episodes of their training set; probes fit on 320 episodes, tested on
    the other 80 (split by episode). Features: CLS and z = projector(CLS), both 192. Targets:
    angle as (cos, sin), T x, y, pusher x, y. Ridge (penalty by cross-validation) and an MLP
    (2 x 256). Control: the same architecture, random weights. 3.5 min.
    6b. **Result, part 2** (test episodes; R^2 for the angle = mean over cos and sin):

        | features | probe | angle R^2 | median angle error (90%) | T x, y | pusher x, y |
        |---|---|---|---|---|---|
        | trained CLS | linear | 0.961 | 3.8 deg (10.8) | 0.988, 0.988 | 0.968, 0.960 |
        | trained CLS | MLP | 0.983 | 1.6 deg (6.2) | 0.991, 0.995 | 0.992, 0.993 |
        | trained z | linear | **0.914** | 5.1 deg (18.3) | 0.978, 0.971 | 0.964, 0.953 |
        | trained z | MLP | 0.970 | 1.9 deg (9.1) | 0.989, 0.988 | 0.981, 0.975 |
        | random weights z | linear | 0.109 | 28.8 deg (117) | 0.149, 0.213 | 0.198, 0.103 |
        | random weights z | MLP | 0.246 | 19.4 deg (103) | 0.254, 0.300 | 0.271, 0.038 |

        (The random model's small median error with near-zero R^2: expert episodes end near the
        fixed target pose, so angles cluster and even a weak guess is often close.)

    7b. **Conclusion, part 2:** by the rule, **LeWM's latent has learned the angle** (z linear 0.914

    > = 0.9; CLS 0.961), and training put it there (random weights: 0.11). Ours, for comparison:
    > no angle at all (about 0 R^2, about 88-90 deg error, E46-E49). Caveat: the frames are from
    > the model's own training episodes (held out from the PROBE, not from the encoder). So a JEPA
    > with SIGReg can learn it: the gap is in our setup (data, architecture, training, or the
    > objective details), which is what the bisection (E50 item 3.2) looks for. Next: the learner's
    > choice of a held-out evaluation and the bisection order.

    5c. **Part 3, prepared (2026-11-28), not run: a held-out evaluation** (the learner: an
    evaluation on training episodes is not trustworthy).
    - Source: DINO-WM's `pusht_noise` (osf.io, 2.79 GB, checksum verified). Its train split IS
      LeWM's training set (18,685 episodes, same order, identical first states); its val split has
      21 episodes (76-167 moves), none in LeWM's data (no val start state matches any of LeWM's
      2.3 M rows; nearest 4-20 u). Not twins either: each val episode's T path differs from its
      nearest training episode by 15-51 u on average (median about 25; a random pair: about 100);
      the success line is 20 u. Origin: human demonstrations (Diffusion Policy) replayed with noise.
    - Conversion (`experiments/push_t/dinowm_to_h5.py`), checked on train episodes 0-1 against
      LeWM's rows: actions exact, states within 1.5e-5, pixels differ by 0.28 / 255 (another video
      decoder), which moves latents by a median 0.40, about a quarter of one move's change (1.49).
      Hence a CONTROL: 21 random training episodes through the same converter, so seen vs unseen
      is the only difference. Action normalisers from the training data in both (local eval.py
      change, le-wm LOCAL-CHANGES.md).
    - **Proposed rule (for the learner to set before running):** the same 5 seeds (42, 1234,
      3072, 7, 99) x 50 tasks on val and on the control. One run varies +-5-6 points, so a 5-seed
      mean +-2.5 and a difference of two means about +-3.5. Val mean >= control mean - 7: no sign
      that the training-set score is inflated. Val mean < control mean - 10: inflated. In
      between: 5 more seeds each. Caveat: 21 episodes only; tasks from one episode are
      correlated. About 40 min.

    **Update 2026-11-30 (corrections to parts 1-3, Claude's errors):**
    - The 18,685 episodes are 185 demonstrations x 101 replays (consecutive blocks of 101 share
      length and first state); val's 21 episodes fit 206 - 185 = 21 other demonstrations. So part
      2's split BY EPISODE leaked: test episodes were replays of fitted demonstrations.
      Rerun split by demonstration (`lewm_angle_probe_by_demo.py`), linear angle R^2:
      z 0.875 on 37 demos unseen by the probe, 0.890 on val (unseen by encoder too); CLS 0.940,
      0.949; MLP on z 0.918, 0.932 (val median error 2.8 deg); random weights about 0. By the rule
      (linear >= 0.9; the rule did not name the feature) z narrowly FAILS, CLS passes. The
      substance stands: the angle is in the latent, on unseen demonstrations too.
    - Part 1: the seed changes BOTH the 50 tasks and the planner's noise (eval.py:123, cem.yaml).
      Issue #82 does not say CUDA and its checkpoint is named `pusht/lewm-default`, maybe not
      the released one: "same model, CUDA" was an assumption, so it is weak support for "reproduced".
      88 (June) vs 92 (now) at seed 42 was blamed on MPS without a test; pymunk, gymnasium and
      OpenCV versions also differ. The 5 runs overwrote June's 50 videos (text results intact).
    - Part 3: ffmpeg and OpenCV give the SAME gap to LeWM's stored frames, so "another decoder" is not
      shown; cause unknown. Gap 0.40 vs 1.49 / 6.78 / 17.28 for frames 1 / 5 / 25 moves apart, and
      vs 0.66 for the live render the second plan already uses (upper bound: setting a state also
      ticks physics once). The first plan uses the STORED frame, not a live one. Measured on one
      episode. The rule's +-3.5 ignores clustering in 21 demonstrations. The 2-task smoke test was
      a run on held-out tasks (2 of 2), though Claude had said none would be run.

    **Part 3, rule set before running (2026-11-30; learner: go ahead):**
    - Two sets, 21 demonstrations each: val (unseen) and control (seen), same converter. 10 fixed
      tasks per demonstration (evenly spaced starts, goal 25 moves later): 210 + 210. LeWM's
      planner and success test unchanged; 3 planner seeds on identical tasks. Training-set action
      statistics. Script `experiments/push_t/lewm_heldout_eval.py`.
    - Gap = control - val success; 95% interval by resampling whole demonstrations (10,000 draws).
      Inflated: interval entirely above 0. Not inflated: entirely below 10 points. Both: real but
      small. Otherwise: inconclusive. Report task difficulty (T shift, turn) of both sets.
    - Checks first: parity with eval.py's stored seed-42 successes; replaying the recorded moves.
    - The comparison is with our own control, not the paper's 96%.
    **Update 2026-11-30:** item 3.1's target was "their reported success within a few points". 87.6%
    vs 96% is 8.4 short, so part 1 did NOT meet it; Claude had swapped in issue #82's 88 as the target.
    Part 1's "reproduced" is withdrawn: it RUNS and plans well, below the paper's figure, cause unknown.

    **Part 3, checks and rule addition (2026-11-30, before any score existed):** parity exact (seed 42:
    92%, the same 50 outcomes as eval.py's stored run, and identical when run twice, so MPS is
    repeatable here; June's 88% differs on 2 tasks, so the "MPS not bit-identical" explanation is
    refuted; other library versions are the likely but untested cause). Recorded moves reach
    100% of the goals in both sets. But the control is EASIER (T shift median 17 vs 25 u, turn 7 vs
    12 deg, T still in 35 vs 26%). Addition: also the gap with the control reweighted to val's mix
    of three strata (T shift < 5, 5-40, > 40 u); if raw and matched verdicts differ: inconclusive.

    **Part 3, result (2026-11-30, 1,260 episodes, rule above): INCONCLUSIVE.**
    | set | seed 0 | seed 1 | seed 2 | mean | same outcome in all 3 seeds |
    |---|---|---|---|---|---|
    | val (unseen demos) | 79.5 | 79.5 | 86.7 | 81.9 | 80% of tasks |
    | control (seen demos) | 88.1 | 88.6 | 87.6 | 88.1 | 87% of tasks |
    - Gap control - val: raw 6.2 points, 95% interval -0.3 to 13.2; difficulty-matched 5.9, -1.0 to
      13.1. Both verdicts: inconclusive. Not shown: inflated (interval reaches 0); also not shown:
      not inflated (interval passes 10). A large gap (above about 13) is unlikely.
    - By T shift < 5 / 5-40 / > 40 u: val 78 / 84 / 82, control 91 / 89 / 83 (n 55/93/62, 73/80/57).
      So matching on T shift does not remove the gap. (Post hoc; turn not matched.)
    - Post hoc, not used for the verdict: one val demo is 50%, its spread across demos 14 points (control 8);
      the gap per planner seed is 8.6, 9.0, 1.0.
    - Why more of the same cannot settle it: half-width now about 7; with 9 planner seeds about 6.8; with 80
      tasks per val demo and 100 control demos about 4.8 (estimates from this run's variance, and
      noisy). The bar was set (0 and 10) without computing this; with a half-width of 7, any observed gap
      between about 3 and 7 was inconclusive by construction. Claude's omission.
    - The control's 88.1% agrees with part 1's 87.6% on other tasks, so the seen-data score is stable here.
      It says nothing about the paper's 96%: cause of that gap still unknown.
    - Meaning for us: LeWM plans at about 82% on unseen demonstrations with the same planner, so it is
      no dead end; whether a part of the 88 is memorised is open.

    **Check of the data itself (2026-11-30):** DINO-WM's train split = LeWM's training file on ALL 2,336,736
    rows (actions within 6e-8, states and velocities within 3e-5; images compared on episodes 0-1 only).
    Action mean/std: LeWM's training data (-0.0078, 0.0069)/(0.2085, 0.2068); DINO-WM hard-coded
    (-0.0087, 0.0068)/(0.2019, 0.2002), origin unknown; val's own (-0.0168, 0.0062)/(0.2063, 0.2073). LeWM's
    eval computes them over the whole file it evaluates (default = the training file, so its numbers are
    right); not saved with the weights. The effect of using val's would be about 1 u per move: small, and
    Claude had overstated it. Our run used the training ones.

8.  (when finished)

## E51. Why does LeWM fail? Footprints of every module, on LeWM's released model (started 2026-12-01)

1. **Question (the learner's):** LeWM reaches 88% on seen demonstrations and 82% on unseen ones, while
   replaying the recorded moves reaches 100%. Which module causes the failures: encoder, predictor, cost,
   planner, or the execution loop? Part 3 of E50 stays open until this is done.
2. **Design (the learner's bottom-up order):** define each module's responsibility, record its footprint on every
   run, compare failures with successes, then swap in a better part to prove the cause.
   - Encoder: keeps the state (pusher xy, T xy, T angle). Reference: true state, probes fit on OTHER demonstrations.
   - Predictor: its latent equals the encoding of what really happens. Reference: Enc(real frame) after each block;
     also on candidates other than the executed plan (the executed one is biased: the planner picked it).
   - Cost: orders end states by the remaining difficulty. Ideal: V*(s, g) = fewest moves to any state that succeeds.
     Stand-in: simulate candidates, encode real end frames, compare the order with max(pos error / 20, angle error / 20 deg).
   - Planner: finds the lowest J(A) = Cost(Pred(z, A), z_g) AS GIVEN; judged only inside the model (regret against the
     lowest J found by any method; a large regret proves a miss, a small one proves nothing).
   - Execution loop: replanning often enough; 25 moves are executed without feedback.
   - Swaps: more search; simulator for the predictor; simulator + true-state cost; replanning more often.
3. **Rules before looking:** thresholds for "good enough" come from SUCCESSFUL runs of the seen set (rule 17). Fixes are
   designed on the seen set only; the 21 unseen demonstrations are looked at to explain, never tuned on, and a chosen
   fix is tested on them once.
4. **Run:** `experiments/push_t/lewm_record.py`, the same 1,260 runs as E50 part 3 with the same seeds and no extra
   random numbers; the check is that every stored outcome is reproduced. Footprints: out/e51_footprints/.
5. **Step 1, recording (2026-12-01):** 1,260 runs recorded (190 MB). The pre-set check (every stored outcome
   reproduced) FAILED: 18 of 1,260 runs (1.4%) differ, 8 success -> fail and 10 fail -> success; means 82.1 (was
   81.9) unseen, 88.3 (was 88.1) seen. Cause found (`lewm_repeat_check.py`, `lewm_physics_check.py`):
   - Not the planner: in a chunk with 3 flips, plan 0 is bit-identical across two processes and the recorder
     (70 of 70, all 30 rounds' costs, zhat). So neither GPU rounding nor the recorder; both of Claude's guesses were wrong.
   - The simulator: `evaluate()` resets with seed None (a random start), then `_set_state` writes the
     task's poses and ticks physics once. Something left over from the random start changes the result:
     17-23 of 70 runs differ right after `_set_state` (up to 2 u in pose, sometimes spin and block speed), 4-10
     end more than 1 u apart, 1 more than 5 u. With a fixed reset seed all 70 are identical (in the passes tried,
     reset seeds 0-4). Which leftover quantity (cached contacts?) is not identified.
   - So E50's "MPS is repeatable" (one repeat in one process) was too strong, and "library versions are the likely cause"
     of June's 88 vs 92 is weakened: the same simulator leftover alone flips about 1 task in 70. Not tested on June.
   - Consequence: the recorded runs are the reference from now on (each has its own measured outcome); the stored E50
     outcomes are superseded for E51. Swaps must reset with a fixed seed, and a flip count must exceed the 1.4% noise.
6. **Step 2, probes** (`lewm_probes.py`; fit on 164 other demonstrations, 16,568 stored frames). Median (90%) error:
   MLP on z, live frames: seen demos angle 2.2 (9.0) deg, T position 6.8 (19.0) u, pusher 12.9 (36.9) u; unseen demos
   2.3 (12.1), 6.0 (18.4), 10.5 (34.7). Linear: 4.4-5.4 deg, 10-14 u, 19-20 u. Stored and live frames give
   about the same errors. Success needs a joint pusher + T position error under 20 u. All frames pooled: failures are
   not yet compared with successes, so this names no cause. A probe error is an UPPER bound on what z lacks (the probe,
   not z, may be the limit).
   The 'stored' rows repeat each of 210 start frames three times (n = 630).
7. **Step 2b, timing:** candidates regenerate exactly from stored mean, std and seed (relative cost difference 0).
   Simulating 300 candidates x 25 moves takes about 2 s, rendering the end frames under 0.5 s. So simulated candidates are
   cheap (encoding 300 frames adds about 0.84 TFLOP, not timed).
8. **Step 3, measurement plan, fixed before looking at any failure (2026-12-01).** Decision it serves: which swap to try first
   (search, predictor, cost, replanning). Counts: 630 runs per set; seen 556 successes / 74 failures (38 tasks failing at
   least once, 13 in all three seeds), unseen 517 / 113; second plans 159 seen, 213 unseen.
   - D(s) = max(|| (pusher, T position) - goal || / 20 u, angle error / 20 deg); D < 1 is LeWM's success test. s-hat(z) = state read
     by the MLP probe. Plan p = 1, 2 starts at t = 25(p-1); block k ends at t = 25(p-1) + 5k.
   - Encoder E_t = max(position error / 20, angle error / 20 deg) of s-hat(z_t) against s_t. Per run: mean of E at the plan's start frame and
     E of the goal frame.
   - Predictor rho = ||zhat_k - z_t|| / ||z_start - z_t|| at the last valid block of the plan (secondary: every k).
   - Planner (plan 1): regret = J(executed) - min(J(executed), J(recorded moves)); convergence: spread (std) at round 30 / round 1.
   - Execution: gap = D-style error between s-hat(zhat_5) and the true state after a completed plan; closest approach (min D over the run),
     its time and which part fails there; contacts.
   - Rule: threshold = 90th percentile among SUCCESSFUL SEEN runs (plan 2: the 85 successes that used two plans). Flagged = worse.
     A module is a SUSPECT if >= 30% of failed seen runs are flagged and the 95% interval (resampling demos) lies above 10%. Repeated in
     the easier and harder half by D at the start. Unseen is reported, changes no threshold. A suspect is not a proven cause.
   - Stage 0: cards from recorded data. Stage 1 (about 25 min): seen only, 38 failed runs (one per failed task) + 100 random successes, 600 simulated
     candidates per plan (CEM rounds 1 and 30): D, C = ||Enc(real end) - z_g||^2, C-hat = ||zhat_5 - z_g||^2; losses
     D_C - D_min (cost), D_Chat - D_C (predictor). Stage 2 (only if the search looks suspicious): 5 CEM restarts. Stop when the
     first swap is clear. The earlier overnight plan (1,632 plans, a 10x search) was dropped as redundant.
9. **Stage 0 results (2026-12-01; `lewm_cards.py`, post hoc checks `lewm_cards_posthoc.py`).** Seen set, flagged share of failures
   (successes are 10% by construction) [95% interval]:
   | card | plan 1 | plan 2 |
   |---|---|---|
   | encoder E | 14% [4, 24] | 1% [0, 4] |
   | predictor rho | **65% [52, 79] SUSPECT** | 12% [5, 20] |
   | execution gap (predictor read in state) | **36% [20, 54] SUSPECT** | 26% [10, 40] |
   | CEM spread at round 30 / round 1 | 11% [3, 22] | 4% [0, 8] |
   | planner regret against recorded moves | 22% [4, 43] (see below) | - |
   - Predictor flag holds in the easier (71%) and harder (63%) halves and on unseen (74% of fails; 16% of successes).
   - Planner regret: the rule broke (threshold = 0, since 98% of successes have none): recorded moves are cheaper than CEM's plan
     in 22% of failures and 2% of successes. Interval reaches 4, so not a suspect; a search miss is still possible in a
     minority (28% of runs on the 13 always-failing tasks).
   - Plan 2's rho ratio is unreliable: its denominator is small when the start is already near the goal (medians about 0.8
     in successes and failures). Encoder E is not flagged.
   - Post hoc, plan 1 block 5, ||zhat_5 - z|| on the EXECUTED plan: full-length successes 3.4, failures 9.0; on the RECORDED moves
     of the same tasks (zhat_rec against z_g): 2.5 in both. The imagined distance to the goal is equal too (sqrt J 1.3 vs
     1.4). So the planner believed it would reach the goal in both cases; failures are where reality differed. Unseen: 5.2 vs
     10.1 executed; recorded 3.9 vs 5.6. By block: failures 1.4, 2.1, 3.1, 5.3, 9.0; successes 1.3, 1.7, 2.1, 2.6, 3.4. In a
     block with T contact the error grows 2-5 times more than without (failures 2.7 vs 0.6 at block 5).
   - Caution: the flag is partly automatic. With J equally low everywhere, a failed end MUST be far from the goal in z.
     What it adds: encoder and cost did see the failure (they were not fooled), and the error sits in the imagination of the
     chosen plan, and not in that of the recorded moves, on the same tasks (seen). It does not say whether the predictor is
     wrong in general, or the planner picked its errors.
   - Failures are near misses: closest approach D median 1.45 seen (1.52 unseen), under 2 in 72%; not mostly stuck or
     wandering. T moved 43 u when it should move 24 (seen medians). Never touched T: 14%. In 58% (unseen 61%) plan 2 ended
     farther from the goal than it started.
   - Verdict under the rule: suspects = predictor and execution gap (one thing seen twice), in plan 1.
10. (next swap: the learner's choice)

**E51 paused 2026-12-08 by the learner** (back to the main problem: the missing T angle in OUR encoder). Stage 0 stands.

## E52. Is the training DATA why our Push-T latent does not encode the T's angle? (2026-12-08; run with the learner's OK, option A)

1. **Hypothesis (the learner's):** the cause is the data. **Test:** train OUR WorldModel unchanged (bring-up settings: encoder
   width 16, D 16, history-2 predictor, lam 1, lr 3e-4, frameskip 1, 64x64 RGB, batch 256, seed 0) on LeWM's Push-T training
   frames instead of our explore() data. One seed, no planning evaluation.
2. **Rule (the learner's, fixed before running):** linear probe of the angle (cos, sin; R^2 = mean of the two), split by
   demonstration, held-out R^2 every 2k steps. "Data implicated": R^2 >= 0.5 by 10k steps (stop there). "Data ruled out":
   R^2 < 0.2 at 20k steps (stop there). In between: report and wait. Compare with our baseline at the same steps.
3. **Baseline curve:** none exists at these settings. The bring-up run (E47) probed with an MLP every 5k steps (angle R^2
   -0.4 to -0.5), and a linear probe only at 30k (cos -0.05, sin -0.03); only the 30k checkpoint is saved. So the baseline must
   be rerun with the same probe (seed 0, same code path).
4. **Data** (`experiments/push_t/lewm_data_convert.py`, run with LeWM's environment; LeWM's repo untouched): 246 random training
   episodes (seed 0) from 136 demonstrations, 30,011 moves (ours: 30,000), 224 -> 64 px by area averaging. Probe test set: DINO-WM's
   21 val demonstrations (unseen by the model and the probe).
5. **Look before training** (`experiments/push_t/e52_look.py`, out/e52/): same physics and conventions (our renderer on LeWM's states
   matches positions and angles), but LeWM's frames also show the green goal T (fixed pose, every frame) and a grey right edge.
   Angle: ours is uniform over 360 deg; LeWM's peaks at 40-50 deg (22% of frames in one 10-deg bin: demonstrations end at the goal
   angle, 45 deg). Turning: ours turns MORE (angle changes > 1 deg in 41% of steps vs 25%; 136 vs 40 deg per 50 moves; median change
   when turning 3.3 vs 1.7 deg). Moves: LeWM's are smaller (median 21 vs 63 u).
6. **Baseline reused, not rerun (the learner: get the signal at the lowest cost):** E52's probe on the saved bring-up
   checkpoints (our data): 3k steps R^2 -0.021 (median error 93 deg), 30k steps -0.020 (95 deg); E47's MLP probe: none at
   5k-30k. Flat at zero, so a rerun would not change the comparison (saved about 50 min).
7. **Result (2026-12-08; `experiments/push_t/e52_data.py train`; 3,242 s = 54 min; 0.16-0.17 s per step):**
   | step | 2k | 4k | 6k | 8k | 10k | 12k | 14k | 16k | 18k | 20k |
   |---|---|---|---|---|---|---|---|---|---|---|
   | LeWM's data: angle R^2 | 0.009 | -0.015 | -0.003 | -0.009 | 0.016 | 0.037 | 0.036 | 0.009 | 0.010 | 0.018 |
   | LeWM's data: median error (deg) | 21 | 19 | 17 | 17 | 14 | 15 | 16 | 17 | 19 | 18 |
   | our data (baseline): R^2 | -0.021 at 3k | | | | | | | | | -0.020 at 30k |
   **Verdict under the rule: DATA RULED OUT** (R^2 0.018 < 0.2 at 20k). Prediction loss fell normally (mse 0.0022 -> 0.0009).
   - The 14-21 deg errors are NOT information: guessing the mean angle on LeWM's val frames gives 15 deg (52% of them lie
     within 20 deg of the goal angle). Post hoc (`e52_check.py`): the same model, probe fitted and tested on our frames (angles
     spread over 360 deg): R^2 -0.015, median error 91 deg (guessing: 81).
   - So neither LeWM's motion nor its rendering (green goal T, border) makes OUR model encode the angle, at 30k moves and
     20k steps. Not tested: LeWM's full amount (2.3M frames; but 5x our own data did nothing, E49).
   - The confound (motion + rendering changed together) does not matter for a negative result: both parts are cleared.
8. **What is left of LeWM's recipe:** the architecture (ViT 224 px encoder, transformer predictor with AdaLN, history 3,
   frameskip 5 together), the training scale (about 140k steps x batch 128 x 4 frames), and LeWM's loss details. Next step: the
   learner's choice.
9. **Speed (measured during the run):** 34 GFLOP per step (encoder 33.8), data loading 0.021 s of 0.17 s, so about 0.2
   TFLOP/s, about 8% of the M1 GPU's peak; LeWM's planning reached 0.7 TFLOP/s. A 2-3x faster step looks possible (not tested).

**Training speed-up (2026-12-08, between E52 and E53; the learner's option C):** `WorldModel.step(stats=False)` skips the
per-step readbacks of logging numbers to the CPU, and `prefetch()` cuts the next batch in a background thread. Weights after 200
GPU steps are bit-identical to the old path (`tests/test_speed_identical.py` checks the same on CPU). Measured: about 0.12 s per
step (E52's run averaged 0.16). The rest is the convolutions' backward pass on the M1 GPU (about 0.09 s); a channels-last layout
made it slower (0.22 s), so it was not used.

## E53. Does LeWM's PREDICTOR make our latent encode the T angle? (2026-12-08; the learner's option A) `experiments/push_t/e53_predictor.py`

1. **Change (one, from the bring-up baseline):** our HistPredictor (residual MLP, history 2) -> LeWM's predictor, ported from
   their code (MIT; `jepa/models/lewm_predictor.py`): moves through their action Embedder; a causal transformer of 6 AdaLN-zero
   blocks (the action shifts, scales and gates each block's computation instead of being concatenated), 16 heads of 64, MLP
   2048, dropout 0.1; then pred_proj (MLP with BatchNorm). It comes with its own window: history 3, a 4-frame window, the loss on
   all 3 next-frame targets. Kept: our data, 64 px CNN encoder, D 16 (their predictor's width = D), SIGReg lam 1 with 64
   directions, Adam 3e-4, clip 1, batch 256, seed 0, frameskip 1.
2. **Rule (E52's, the learner's, reused):** linear angle probe R^2 on our held-out trajectories every 2k steps; >= 0.5 by 10k:
   predictor implicated (stop); < 0.2 at 20k: ruled out (stop); in between: report and wait. Baseline: flat at -0.02 (E52 item 6).
3. **Stopped at 2k steps (the learner: bisect instead):** R^2 -0.034 at 2k (0.34 s per step). Not a result.
4. **Revised: the cheap half of a bisection** (the learner, 2026-12-08). Differences left between our setup and LeWM's:
   1 encoder (64 px CNN vs 224 px ViT), 2 predictor, 3 history 3 + loss on 3 targets, 4 D 192 + BatchNorm projector, 5 LeWM's
   SIGReg (1024 directions, weight 0.09, knots 0-3, x batch size, per time step), 6 AdamW 5e-5 + weight decay 1e-3, 7 frameskip 5,
   8 training length (about 140k steps). This run changes 2-7 together (`experiments/push_t/e53_cheap_half.py`); keeps the
   encoder, our data, batch 256, clip 1, the 20k budget. Same rule. If the angle appears: split {2, 3} vs {4-7}. If not: the cause
   is in 1 or 8 (or needs both halves), and the next run is LeWM's full recipe at our budget (needs a rented GPU).
   Caveat: lr 5e-5 is LeWM's, set for about 140k steps; at 20k it may learn too slowly (6 interacts with 8).
5. **Not run: killed by the OS for memory (exit 137)**, with swap 13 of 14 GB already used; relaunched twice by mistake and the
   Mac froze. No result. Memory rule since then: check swap before any GPU run; 137 = stop and report.
6. **Desk checks (2026-12-08, numpy on CPU, no training) for the ours-vs-LeWM comparison:**
   - **SIGReg strength.** Both statistics on the same z (B 128, T 4, D 192, 1024 directions). LeWM's value / ours: 130 (z at
     half scale), 141 (z on a random 5-dim sheet). LeWM multiplies by the batch size (128); its knots and weights differ a little.
     So LeWM's weight 0.09 acts like **our lam about 12**; E48's "LeWM's latent" (lam 0.1) was about **120x weaker** than LeWM's.
     (On a true Gaussian the ratio is 523, but there both values are only sampling noise, which ours averages over 512 latents.)
   - **How much of z LeWM's released model uses**: 38,544 latents recorded in E51 (planning episodes): participation ratio
     60.6 of 192, 64 dims for 90% of the variance, mean std per dimension 0.99 (SIGReg's target is 1). Ours: 9.5 of 16
     (bring-up), 5.5 of 192 (E48). LeWM's regulariser is obeyed; ours at lam 0.1 was not (SIGReg about 20x its floor, E48).
   - H-JEPA's flat Push-T config (`~/Projects/H-JEPA/h_jepa/config/train/base/pusht.yaml`) keeps the same SIGReg (x batch size,
     weight 0.09), encoder, lr, batch, history 3, frameskip 5; its predictor is smaller (depth 4, 8 heads, MLP 1024); it adds a
     1-step rollout loss; 9-10 epochs.
7. **SIGReg strength at D 192 (2026-12-08, the learner: go)** `experiments/push_t/e53_sigreg.py`, log `out/e53_sigreg.log`.
   - **Change (one, from E48's model):** our SIGReg at lam 0.1 -> LeWM's SIGReg (x batch size, per time step) at weight 0.09,
     with batch 128 (LeWM's; the batch is part of its strength; acts like our lam about 12). Kept: CNN 64 px width 16, D 192,
     BatchNorm projector 2048, 1024 directions, HistPredictor history 2, our data, Adam 3e-4, clip 1, frameskip 1, seed 0.
   - **Rule (E52's):** linear angle R^2 >= 0.5 by 10k: implicated; < 0.2 at 20k: ruled out; in between: report and wait.
   - Before it: `explore_s0.npz` was missing from the cache (folder changed 19:09, before a restart); regenerated from its
     seed (45 s); the same call rebuilt `held_s777` bit-identical. Memory test, 50 steps at batch 64: 1.04 GB GPU, 0.114 s/step.
     Gate changed by the learner: free memory >= 30% plus a watchdog at 15% (swap stays high after pressure ends).
   - **Result** (0.125 s per step, 2,420 s = 40 min, watchdog never fired):

     | step | angle R^2 | median angle error | pusher R^2 | dims used | mse | SIGReg (LeWM's scale) |
     | ---- | --------- | ------------------ | ---------- | --------- | ------- | ----- |
     | 2k   | -0.133    | 92 deg             | 0.76       | 46.1      | 0.0456  | 0.997 |
     | 4k   | -0.082    | 83                 | 0.80       | 54.8      | 0.0261  | 0.937 |
     | 6k   | -0.013    | 70                 | 0.81       | 59.2      | 0.0228  | 0.868 |
     | 8k   | 0.030     | 62                 | 0.82       | 62.2      | 0.0196  | 0.795 |
     | 10k  | 0.089     | 57                 | 0.84       | 64.2      | 0.0163  | 0.851 |
     | 12k  | 0.152     | 49                 | 0.82       | 67.1      | 0.0160  | 0.806 |
     | 14k  | 0.213     | 44                 | 0.82       | 68.3      | 0.0163  | 0.722 |
     | 16k  | 0.263     | 39                 | 0.82       | 69.7      | 0.0125  | 0.734 |
     | 18k  | 0.344     | 33                 | 0.79       | 70.6      | 0.0126  | 0.716 |
     | 20k  | **0.362** | **33**             | 0.77       | 72.2      | 0.0096  | 0.684 |

     Constant-guess median error on this test set: 81 deg (rule 15f), so 33 deg is real angle information.
     Controls on the same probe: bring-up -0.02 (flat); E52 (LeWM's data) 0.018 at 20k.
   - **Verdict by the rule: in between (0.362).** Not ruled out; not the 0.5 by 10k asked for. First variant in E46-E53 whose
     angle R^2 rises steadily, and still rising at 20k (+0.02 over the last 2k, slowing). LeWM's released z: 0.875.
   - Costs: pusher R^2 0.77 (E48: 0.99). z uses 72 dims (LeWM 61; E48 5.5).
   - Limits: one seed; batch 128 vs the controls' 256 (half the windows seen, which works against the hypothesis);
     strength and batch changed together; not planned with.
8. **Continued to 40k (2026-12-08, the learner: A)** `e53_sigreg.py resume`, log `out/e53_sigreg_40k.log`. From the 20k
   weights (Adam restarted its moments; new data order, rng 1). Rule set before: R^2 >= 0.6 at 40k: strength + length
   enough; < 0.45: plateau; between: report. 0.119 s per step, 2,408 s; watchdog never fired.

   | step | 22k | 24k | 26k | 28k | 30k | 32k | 34k | 36k | 38k | 40k |
   | ---- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
   | angle R^2 | 0.411 | 0.457 | 0.501 | 0.525 | 0.565 | 0.579 | 0.603 | 0.610 | 0.633 | **0.657** |
   | median error (deg) | 29 | 27 | 25 | 23 | 22 | 20 | 19 | 20 | 19 | **17** |
   | pusher R^2 | 0.78 | 0.76 | 0.76 | 0.76 | 0.75 | 0.74 | 0.73 | 0.74 | 0.73 | 0.74 |
   | dims used | 74.0 | 74.5 | 75.0 | 77.2 | 77.1 | 77.5 | 79.1 | 80.1 | 80.4 | 82.0 |

   - **Verdict by the rule: strength + length enough (0.657 >= 0.6).** No dip after the restart. Still rising, slowly
     (about +0.02 per 2k). LeWM's released z: 0.875 (more steps, its encoder and predictor).
   - **The cost stays:** pusher R^2 settled at 0.73-0.74 (E48 0.99). LeWM keeps both; what protects the pusher there is open.
   - Limits: one seed; strength and batch changed together; not planned with.
9. **Same-probe check and planning (2026-12-08; the learner questioned the pusher comparison).**
   - **The pusher numbers in items 7-8 compared different probes**: E48's 0.99 was an MLP probe, items 7-8 a linear one.
     All four saved encoders on both probes (fit every 5th training frame, test the 400 held-out trajectories;
     `jepa/tools/diagnostics.state_probe`, MLP 2 x 256, 2k steps):

     | model | pusher x/y MLP | pusher x/y linear | T x/y MLP | T x/y linear | cos/sin MLP | cos/sin linear |
     | ----- | -------------- | ----------------- | --------- | ------------ | ----------- | -------------- |
     | bring-up 30k (D 16, lam 1) | 0.98/0.99 | 0.21/0.22 | 0.85/0.87 | -0.12/-0.02 | -0.27/-0.44 | -0.03/-0.02 |
     | E48 10k (D 192, lam 0.1)   | 0.99/0.99 | 1.00/1.00 | 0.88/0.88 | 0.90/0.89 | -0.21/-0.32 | -0.13/-0.11 |
     | E53 20k                    | 0.89/0.87 | 0.79/0.75 | 0.95/0.95 | 0.89/0.89 | 0.74/0.73 | 0.41/0.32 |
     | E53 40k                    | 0.87/0.84 | 0.74/0.73 | **0.96/0.96** | 0.90/0.90 | **0.86/0.84** | 0.66/0.65 |

     - Against its control (E48) on the same probe the pusher does drop: MLP 0.99 -> 0.86, linear 1.00 -> 0.74. Smaller on
       the MLP probe than items 7-8 implied. The T position improves (MLP 0.88 -> 0.96).
     - Inside this run the pusher does not rise with the angle: MLP 0.88 (20k) -> 0.86 (40k); linear peaked 0.84 at 10k.
     - Linear vs MLP differ a lot for the bring-up (0.21 vs 0.98): a linear probe alone can call present information absent.
   - **Planning** (`pusht_eval.py`, the same 50 tasks, LeWM's protocol, 69 s): success 0% (latched and end); T only 6% latched,
     4% at the end; final T distance 81 u, final angle error 40 deg. E48: 0%, T only 12%, 76 u, 26 deg. Bring-up: 2%, 16%.
     **The angle in the latent did not make planning work.** Not separated yet: the predictor (E47: an MLP learns contact
     slowly even from true states; E51: LeWM's failures point at its predictor), the pusher loss, or the cost.
10. **On to 80k, the predictor check, a learning-rate drop, planning (2026-12-08, the learner: run both, then the low-lr test).**
    - **80k** (`e53_sigreg.py resume80`, from 40k, rng 2, 0.123 s/step, 81 min). Rule set before: linear angle R^2 >= 0.8 at
      80k: length closes most of the gap; pusher MLP >= 0.95: "both rise"; < 0.8: trade-off.

      | step | 50k | 60k | 70k | 80k |
      | ---- | --- | --- | --- | --- |
      | angle R^2 linear | 0.719 | 0.739 | 0.763 | **0.772** |
      | median angle error | 15 | 15 | 13 | 13 deg |
      | pusher x/y MLP | 0.85/0.84 | 0.86/0.83 | 0.85/0.83 | 0.83/0.82 |
      | T x/y MLP | 0.96 | 0.96 | 0.96 | 0.96 |
      | cos/sin MLP | 0.87/0.86 | 0.88/0.88 | 0.88/0.87 | 0.88/0.88 |
      | pusher linear | 0.73 | 0.69 | 0.70 | 0.68 |

      **Verdict: in between on both.** The angle levels off at about 0.77 linear / 0.88 MLP from about 60k; the pusher does not
      rise with it (MLP 0.83, linear drifting down 0.73 -> 0.68). Length alone does not close the gap to LeWM's 0.875 (linear).
    - **Predictor check** (`e53_predictor_check.py`, 80k model; MLP probe z -> state fit on training frames; 5-move imagination
      vs the real frame, medians):

      | moves | cases | T position: imagined / encoded (probe floor) | angle | pusher |
      | ----- | ----- | --------------------------------------------- | ----- | ------ |
      | recorded, T moved | 169 | 36.8 / 16.6 u | 18.3 / 6.8 deg | 46.1 / 21.9 u |
      | recorded, T still | 231 | 25.5 / 21.9 u | 9.4 / 7.8 deg | 64.2 / 43.8 u |
      | planner, T moved  | 174 | **31.8 / 17.1 u** | 14.2 / 6.0 deg | 41.5 / 26.9 u |
      | planner, T still  | 326 | 24.6 / 22.0 u | 8.3 / 7.4 deg | 85.1 / 78.8 u |

      Rule: implicated if planner/T-moved imagined >= 2x floor and >= 20 u: 31.8 / 17.1 = **1.86x: not implicated, by a hair**;
      not planner-specific (recorded moves 36.8 u, worse). **The floor itself is coarse**: reading the real frame, the T is
      placed 17-22 u off and the pusher 22-79 u off, against a success tolerance of 20 u. At 64 px one pixel is 8 u (20 u =
      2.5 px); E46's supervised CNN at 64 px: T error 23 u. Unexplained: the pusher floor of 79 u on planner moves with the T
      still (the planner may drive the pusher where the data is thin; not checked). Limit: the floor is partly the probe's.
    - **Learning-rate drop** (`e53_sigreg.py lowlr`: 80k -> 85k at lr 3e-5, rng 3). Rule set before: angle R^2 at 85k >= 80k +
      0.03: the schedule matters. Result: 0.772 -> 0.774, 0.776, 0.778, 0.780, 0.780 (+0.008): **no immediate jump** (the plateau
      is not lr jitter). Corrected scope (the learner, same day): a SLOW gain is not ruled out: the slope rose from about
      +0.001 per 1k (70k-80k, lr 3e-4) to about +0.0016 per 1k; held for 50k steps that is +0.08 (about 0.86). 5k steps cannot
      separate that from noise (last 1k flat). The prediction loss fell 34% (mse 0.0065 -> 0.0043). MLP probe unchanged.
    - **Planning** (same 50 tasks): 80k: success 2% latched, 0% end; T only 12% latched, 10% end; final T 68 u, 28 deg. 85k: 2%,
      0%; 12%, 4%; 91 u, 31 deg. Bring-up: 2% / 16%. **No better than before.**
    - Limits: one seed; the probe floor mixes the latent's precision with the probe's.
11. **Precision against LeWM's latent, same probe recipe (2026-12-08, the learner: yes).** LeWM's numbers are E51 step 2
    (sklearn MLP 2 x 256 with early stopping, and ridge; fit on 16,568 frames of 164 demos, tested on demos it never saw,
    live frames). Ours: the same recipe on our z, fit on 6,600 training frames (every 5th), tested on the 4,800 held-out frames.
    Median (90th percentile) error:

    | latent | probe | T position (u) | T angle (deg) | pusher (u) |
    | ------ | ----- | -------------- | ------------- | ---------- |
    | LeWM (released), seen / unseen demos | MLP | **6.8 (19.0) / 6.0 (18.4)** | **2.2 (9.0) / 2.3 (12.1)** | 12.9 (36.9) / 10.5 (34.7) |
    | LeWM | linear | 10-14 | 4.4-5.4 | 19-20 |
    | ours E48 10k (lam 0.1) | linear | 41.0 (56.8) | 84 (161): none | **3.6 (8.8)** |
    | ours E48 10k | MLP | 42.3 (61.0) | 90 (161) | 11.7 (24.2) |
    | ours E53 80k (LeWM's strength) | linear | 34.3 (65.0) | 12.9 (37.5) | 45.2 (140) |
    | ours E53 80k | MLP | **27.8 (58.1)** | **8.9 (29.8)** | **43.5 (119)** |

    - **The precision gap is real and large:** our best latent places the T about 4x worse than LeWM's (28 vs 6-7 u median;
      the success tolerance is 20 u) and the angle 4x worse (8.9 vs 2.2 deg).
    - **64 px is not a hard limit:** E48's latent reads the pusher to 3.6 u, under half a pixel (8 u). So our CNN at 64 px can
      be precise; it is precise about what its training rewards. At LeWM's strength the pusher drops to 44 u.
    - Limits: different test data (their expert demos with the goal T drawn; our exploration frames), fewer fit frames (6,600 vs
      16,568), and the sklearn MLP is not reliably better than ridge here (E48 pusher 11.7 vs 3.6 u): probe errors are upper bounds.
12. **Overnight (2026-12-08/09, the learner: run A then B).** Chain `out/e53_chain2.log`, memory gate + watchdog, no incidents.
    - **A: frameskip 5 at the E53 setting** (`e53_sigreg.py fs5`; from scratch, frames 5 moves apart, moves in blocks of 5;
      40k steps, 0.118 s/step, 81 min). Rule set before: at 40k, precision probe (E51's recipe) T median <= 15 u AND angle
      <= 5 deg: frameskip implicated. Control: the frameskip-1 run at 40k on the same probe (measured before the run).

      | step | 10k | 20k | 30k | 40k | control (fs 1) 40k |
      | ---- | --- | --- | --- | --- | ------------------ |
      | angle R^2 linear | 0.254 | 0.450 | 0.512 | 0.561 | 0.657 |
      | MLP probe pusher x/y | 0.89/0.85 | 0.83/0.81 | 0.80/0.75 | 0.78/0.70 | 0.87/0.84 |
      | MLP probe T x/y | 0.91/0.93 | 0.91/0.92 | 0.90/0.91 | 0.89/0.90 | 0.96/0.96 |
      | MLP probe cos/sin | 0.48/0.40 | 0.56/0.53 | 0.61/0.60 | 0.64/0.63 | 0.86/0.84 |
      | precision MLP: T position (median u) | 34.2 | 36.3 | 36.1 | **38.6** | 27.7 |
      | precision MLP: angle (median deg) | 27.7 | 20.3 | 19.3 | **18.3** | 9.8 |
      | precision MLP: pusher (median u) | 37.5 | 45.1 | 50.0 | 53.2 | 38.6 |

      **Verdict: not implicated; frameskip 5 makes every readout worse** after a faster start (angle R^2 0.25 vs 0.09 at 10k).
      Planning (fs-5 planner, same 50 tasks): 0% success, T only 4%, final T 103 u, 34 deg. Not checked: why (fewer distinct
      windows per episode; a 10-number move block into the same MLP predictor).
    - **B: low learning rate for longer** (`lowlr2`: 85k -> 105k at lr 3e-5, rng 4, 0.123 s/step). Rule set before: linear angle
      R^2 >= 0.82 at 105k: the slow gain is real. Linear R^2: 0.780 (85k), 0.784 (90k), 0.787 (100k), 0.786 (104k). Precision
      MLP at 100k: T 28.0 u, angle 8.6 deg, pusher 44 u (80k: 27.8, 8.9, 43.5). **Verdict: no slow gain** (+0.006 in 19k
      steps; the rule needed +0.04). The prediction loss kept falling (mse 0.0043 -> 0.0036).
      Bug: 105k is not a multiple of the 2k probe interval, so the final probe and checkpoint were skipped; the 104k probe is
      the last, the 100k checkpoint the latest saved (fixed in the script). Planning at 100k: success 2% / 0%, T only 10%,
      final T 83 u, 29 deg.
    - **Where this leaves the angle question:** at our resolution, encoder, predictor and data, the angle settles at about 0.78
      linear / 0.88 MLP and the T at about 28 u, whatever the schedule; frameskip 5 makes it worse. Left of LeWM's recipe:
      its predictor (transformer, 3 targets) and its encoder (ViT, 224 px).
13. **Pictures: what success looks like, and how far off we are (2026-12-09, the learner).** `experiments/push_t/e53_viz.py`
    -> out/e53_viz_1_success.png, _2_runs.png, _3_closeness.png. Our planner re-run with states recorded after every move
    (`evaluate(..., states=True)`; same 50 tasks; bring-up 30k and E53 100k, same success as before: 2% / 2%); LeWM: the 630
    recorded E51 runs (control set, 210 tasks x 3 seeds). D = max(|(pusher, T) - goal| / 20 u, angle error / 20 deg).

    | | start D (median) | closest D (median) | closest: position / angle (median) | reach D < 1 | D < 2 |
    | - | - | - | - | - | - |
    | LeWM | 6.4 | **0.85** | 17 u / 2 deg | 88% | 97% |
    | ours E53 100k | 12.3 | **6.3** | 126 u / 23 deg | 2% | 8% |
    | ours bring-up | 12.3 | 3.3 | | 2% | 18% |

    Difficulty-matched (start D 5-10): LeWM 85% success, median closest D 0.86 (n 336); ours 0%, median closest D 5.0 (n 15).
    - **We are far off, not close**: at its best moment our median run is still 6x outside the success box (126 u), so the
      64 px margin (20 u = 2.5 px, figure 1) is not what blocks us now. The planner hardly moves toward the goal (closest D
      ~ half the start D); the pusher wanders (figure 2).
    - Our tasks start about twice as far as LeWM's (D 12.3 vs 6.4): a confound for any rate comparison, not for "far off".
    - The bring-up gets closer than E53 (3.3 vs 6.3) despite having no angle: a better latent did not make the planner better.
14. **LeWM's predictor on the E53 setting (2026-12-09, the learner: run the LeWM predictor test).** `e53_sigreg.py pred`:
    the E53 setting (LeWM's SIGReg 0.09, batch 128, D 192, frameskip 1, our CNN at 64 px, Adam 3e-4 constant) with LeWM's
    predictor (causal transformer, 6 AdaLN-zero blocks, history 3, 4-frame windows, loss on the 3 next frames), from
    scratch, 40k steps, seed 0. 62 GFLOP per step (ours 27), 0.275 s per step on the M1 (about 0.23 TFLOPS, ~9% of peak).
    Rule (set before): precision probe at 40k, T median <= 15 u AND angle <= 5 deg -> the predictor is implicated.

    | precision probe (MLP), median | 10k | 20k | 30k | 40k | control (our predictor) 20k / 40k |
    | - | - | - | - | - | - |
    | T position | 38.3 u | 38.0 | 38.1 | **35.0** | 28.8 / 27.7 |
    | angle | 45.5 deg | 38.3 | 35.9 | **28.9** | 14.4 / 9.8 |
    | pusher | 30.0 u | 27.8 | 30.9 | 31.1 | 36.6 / 38.6 |

    Linear angle R2 stayed at or below 0 for all 40k steps (-0.010 at 40k; control 0.657); MLP cos/sin R2 0.36/0.38.
    - **Fails its rule**, by far: worse than the control on T and angle, slightly better on the pusher.
    - Confound (flagged during the run, should have been flagged before): the optimiser was ours (Adam 3e-4, no warm-up);
      LeWM trains this predictor with AdamW 5e-5 and warm-up. So the verdict is "LeWM's predictor under our optimiser
      does not help", not "LeWM's predictor does not help". Untested guesses for the slowness: lr too high for a
      transformer; AdaLN-zero starts as a copy of the input, which rewards slow features; 3-frame history.
    - SIGReg was LeWM's at 0.09 as in the control (code checked; logged SIGReg 0.71-0.90, same range).
15. **Does the planner's cost order states like the true distance? (2026-12-09, the learner: run C).**
    `experiments/push_t/e53_cost_geometry.py` (CPU, 22 s, no training). Cost c = ||E(o) - E(o_goal)||^2 (the planner's);
    true D as in item 13. Spearman rho(c, D) inside D bins, per goal (median over goals; the planner only compares states
    for one goal). The pooled version (all goals mixed) was the first run; per goal was added after it, both kept.
    Ours: held_s777 states + our 50 planner runs x the 50 eval goals. LeWM: its 630 recorded runs x own goal + 20 others.
    Rule (set before): in the approach bin D 5-15, E53 rho < LeWM's - 0.2 -> geometry implicated; within 0.1 -> not.

    | rho(c, D), median per goal | D 2-5 | D 5-15 (approach) | in 5-15, pooled rho of c with: pusher / T / angle |
    | - | - | - | - |
    | bring-up 30k | +0.58 | **+0.36** | +0.37 / +0.22 / -0.02 |
    | E53 100k | +0.29 | **+0.06** | +0.01 / +0.11 / +0.04 |
    | LeWM | +0.47 | **+0.11** | +0.05 / +0.16 / +0.03 |

    - **By the rule, not implicated** (0.06 vs 0.11). But the cost barely orders far states for LeWM either, so far-range
      ordering is not what makes LeWM succeed; the test cannot separate us there.
    - Nearer the goal (D 2-5) LeWM's cost orders states better than E53's (0.47 vs 0.29: the 'unclear' band, not ruled).
    - The bring-up's cost orders states best, through the pusher; it also plans closer (item 13: closest D 3.3 vs 6.3).
    - Limits: different state sets for ours and LeWM; rank only, not the cost's local slope; the D 0-2 bin has too few
      pairs for ours (0-1 goals).
16. **Simulator swap: search, predictor or cost? (2026-12-09, the learner: run it).** `experiments/push_t/e53_sim_swap.py`,
    CPU, 4 workers; S-true 13 min, S-latent 35 min. Our planner's settings unchanged (300 x 25-move candidates, 30 rounds,
    30 elites, end state scored, 5 moves executed per plan, 50 moves); first 20 eval tasks. Candidates simulated in fresh
    physics spaces from the live poses and velocities. Control: item 13's records of the same 20 tasks.
    Rule (set before): S-true >= 70% search adequate, < 30% stop; S-latent >= 50% predictor, <= 10% cost, between both.

    | arm (futures / score) | success | closest D, median | closest D < 2 | end D, median |
    | - | - | - | - | - |
    | control (our predictor / latent cost) | 0% (0/20) | 7.93 | 5% | 15.1 |
    | S-true (simulator / true D) | 35% (7/20) | 1.53 | 60% | 5.0 |
    | S-latent (simulator / latent cost, E53 100k) | 20% (4/20) | **1.40** | 70% | 7.5 |

    - **By the rule: stage 1 in the middle band (search partly limiting); stage 2 'both'.**
    - The closest-approach readout is sharper than success: with true futures, our latent cost brings the T as close
      as the true distance does (median 1.40 vs 1.53). Swapping the predictor for the simulator moves us from 7.9 to
      1.4; swapping the cost changes little. **The predictor is the main cause of being far off.**
    - The last step is lost by everyone: S-latent misses 5 tasks at D 1.01-1.07 (our latent's precision, T 28 u, item
      11); S-true also fails 13/20 and ends far from where it was closest (end 5.0 vs closest 1.5). The planner scores
      only the end state 25 moves ahead, so near the goal it still plans a 25-move path and drifts away. Untested.
    - Item 15's far-range rank test said the cost barely orders far states; this swap shows that does not stop it
      from steering when futures are true (CEM compares candidates from one start, a local comparison).
17. **Does our predictor's error compound over the planner's 25 steps? (2026-12-09, the learner: run 1).**
    `experiments/push_t/e53_horizon.py`, CPU, 81 s, E53 100k. A: 150 fresh trajectories (seed 777, 27 moves), imagined
    T position (MLP probe, E51 recipe) vs the true state at step k; floor = probe on the real frame; copy = probe on the
    start frame (nothing moves). B: 20 eval tasks x 300 random candidates; rank correlation of the imagined cost with the
    cost of the encoded simulated end (what S-latent used), at horizons 5 / 10 / 25.
    Rule (set before): compounding if B's rho at H 25 < 0.5 while at H 5 >= 0.7 and A's error at k 25 >= 2x at k 5;
    if rho at H 5 < 0.5 already: wrong at short range too.

    | k | 1 | 5 | 10 | 25 |
    | - | - | - | - | - |
    | T error, imagined (u) | 28.5 | 35.4 | 46.4 | **99.9** |
    | floor (real frame) | 28.4 | 22.0 | 21.0 | 19.7 |
    | copy (nothing moves) | 29.7 | 33.0 | 56.0 | **117.4** |

    B: rho H 5 **+0.35**, H 10 +0.20, H 25 +0.12 (median over 20 tasks).
    - **By the rule: wrong at short range too, not only compounding** (rho 0.35 at H 5).
    - The imagined T tracks the "nothing moves" guess (100 vs 117 u at k 25; real frame 20 u): our predictor barely
      predicts the T being pushed, so imagined plans hardly differ in what they do to the T.
    - The error does grow 2.8x from k 5 to 25, so compounding adds to it.
    - Answer to the learner: item 16's S-true (true futures, true score) succeeded only 35%: the search is a second,
      model-independent bottleneck (end-state-only scoring, 300 x 30 samples over 50 numbers, far starts). Untested.
18. **(running) LeWM's predictor with LeWM's optimiser** (`e53_sigreg.py pred2`): AdamW 5e-5, wd 1e-3, warm-up 400 steps
    from 0, cosine to 0 at 40k (LeWM's LinearWarmupCosineAnnealingLR defaults: 1% warm-up). Rule as item 14. Result: a
    later entry.
19. **Our planner vs LeWM's, and S-true with LeWM's move size (2026-12-09, the learner: "with true state, physics and
    cost only 35%: how can LeWM get 88%? Is there a bug?").** Line-by-line comparison with le-wm (config/eval/pusht.yaml,
    solver/cem.yaml, stable_worldmodel/solver/cem.py, policy.py, jepa.py criterion): same 300 / 30 / 30, same end-state
    squared-distance cost, same 25-move plan; LeWM replans every 25 moves (2 plans), ours every 5; LeWM's warm start
    reuses nothing (the whole plan is executed). **One large difference: move size.** LeWM samples N(0, 1) in the data's
    standardised units (expert move std 0.21 x 100 u = 21 u), unclipped; ours N(0, 1) clipped to +-1 x 100 u (std 72 u,
    32% pinned at 100 u). Our exploration data's moves: std 50 u.
    Test: S-true with the starting spread 0.21 (`e53_sim_swap.py true21`, CPU 3 workers, 20 min). Rule (set before):
    >= 70% move size is the main cause; <= 45% not (look for a bug); between partly.

    | S-true arm | success | closest D, median | closest D < 2 | end D, median |
    | - | - | - | - | - |
    | move spread 1 (72 u) | 35% (7/20) | 1.53 | 60% | 5.04 |
    | move spread 0.21 (21 u, LeWM's) | 40% (8/20) | 1.28 | 60% | **2.38** |

    - **By the rule: move size is not the main cause** (40%). It stops the drift away from the goal (end D 5.0 -> 2.4)
      but reaches the goal on about as many tasks; the tasks it wins differ (4 both, 3 only old, 4 only new): small moves
      lose the far-start tasks (10, 11: start D 21-22).
    - Next, by the rule: look for a bug. The decisive check is S-true on LeWM's own tasks.
20. **S-true on LeWM's own tasks (2026-12-09, the learner: run it).** `e53_sim_swap.py lewm21`: 20 of LeWM's recorded
    runs (seed 0, tasks 0, 10, ..., 190; its start state, its expert goal 25 steps later), true futures, true D, LeWM's
    move size; CPU 3 workers, 20 min. Rule (set before): >= 80% no bug, our tasks harder; <= 50% something in our
    simulator or planner is wrong. Caveat found during the run: these 20 are harder than LeWM's average (start D median
    10.6 vs 6.4); LeWM itself succeeded on 14/20 (70%) of them.
    - **Result: 30% (6/20), against LeWM's 70% on the same tasks.** By the rule: something is wrong.
    - **Not the simulator**: replaying LeWM's recorded moves (42 runs) through our simulator reproduces its record
      (pusher after 1 move 0.09 u; T after 25 moves 0.25 u, at the end 0.33 u median, 90% 2.7 u).
    - So our planner, given the TRUE physics, loses to LeWM's planner with a learned model on the same tasks; it fails
      even from start D 3.9 (task 18: closest 2.5). Lead: the score D = max(pos / 20, angle / 20) is flat for every
      candidate that improves only the smaller part; LeWM's latent cost is a smooth sum. Untested.
21. **LeWM's own solver on our simulator with D (2026-12-09, the learner).** `experiments/push_t/e53_lewm_solver.py`,
    run with the le-wm venv: stable_worldmodel's CEMSolver, unmodified, with LeWM's eval config (horizon 5 blocks x 5
    moves, receding horizon 5 blocks = all 25 moves executed, 2 plans in 50 moves; 300 samples, var_scale 1, 30 steps,
    top 30, seed 42; moves in standardised units -> LeWM's expert stats -> x 100 u). Model = our simulator, score = D.
    Same 20 LeWM tasks as item 20. CPU 3 workers, 4 min.
    Rule (set before): >= 60% our loop is at fault; <= 40% the score D is at fault.
    - **Result: 90% (18/20)**, landing almost on the goal (closest D 0.01-0.1); LeWM's own system 70%, our loop with
      the same simulator and D 30%. **By the rule: our planning loop is at fault**, not D, not the simulator.
    - Every planner result in items 13-20 ran on our loop design (replan every 5 moves of a 25-move end-scored plan),
      and so does our real planner (`evaluate` + `cem_history`): all understated.
    - LeWM's learned model costs it about 20 points (90% perfect physics vs 70%).
    - Differences left: execution (all 25 moves then replan vs 5 then replan), plan end aligned with the budget end,
      unclipped standardised moves with the data's mean, no spread floor, current mean kept as candidate 0. Lead:
      execution (elite-mean first moves of an end-scored plan are barely constrained). Untested.
22. **Our encoder + predictor inside LeWM's planner and cost (2026-12-09, the learner).**
    `experiments/push_t/e53_ours_in_lewm_solver.py` (le-wm venv): LeWM's CEMSolver and eval config unmodified (as item 21),
    LeWM's cost ||last imagined latent - E(goal)||^2; the world-model slot holds our encoder + predictor (frames: our
    renderer at 64 px; our predictor chained 25 single moves; start history = start frame, move 0). Same 20 LeWM tasks.
    CPU, 10-14 s per arm. Rule (set before): >= 50% close to LeWM's models; <= 20% far worse (predictor first).

    | world model in LeWM's planner + cost | success | closest D, median | vs LeWM per task |
    | - | - | - | - |
    | simulator + true D (oracle, item 21) | 90% (18/20) | ~0.05 | |
    | LeWM's encoder + predictor | 70% (14/20) | | |
    | **ours, bring-up 30k** | **30% (6/20)** | 2.52 | all 6 also LeWM wins |
    | **ours, E53 100k** | **10% (2/20)** | 2.94 | both also LeWM wins |

    - **By the rule: E53 is far worse (predictor first); the bring-up is in between.** Neither solves a task LeWM fails.
    - In LeWM's loop our models plan far better than in ours (our loop: 0-2% on our own tasks), so the 0-2% was mostly
      the loop; the remaining gap to LeWM (70%) is our models.
    - The bring-up (no angle in its latent) again beats E53 (item 13): the latent with more state information plans
      worse. Consistent with item 17 (E53's predictor barely moves the T). 20 tasks: 6 vs 2 is suggestive, not settled.
23. **Item 18's result, and LeWM's predictor design in LeWM's planner (2026-12-09, the learner: "do 1 when pred2 finishes").**
    pred2 (LeWM's predictor design + LeWM's optimiser: AdamW 5e-5, wd 1e-3, warm-up 400, cosine to 0), 40k steps, 0.275 s
    per step. Probes at 40k (precision probe, MLP, median): T 37.0 u, angle 53.3 deg, pusher 37.6 u; linear angle R2 -0.11
    throughout (never appeared). **Fails item 14's rule** (T <= 15 u and angle <= 5 deg), and is worse than pred (35 u,
    29 deg) and the E53 control (28 u, 10 deg). At 40k the cosine schedule has decayed lr to 0, so it would not improve
    by itself.
    Planning (`e53_ours_in_lewm_solver.py pred / pred2`, LeWM's CEMSolver + LeWM's cost, same 20 LeWM tasks; LeWM's
    predictor rolled out on the last 3 latents and moves; CPU, ~25 min per arm). Rule (set before): >= 40% LeWM's
    predictor design is a large part of our gap; within 10 points of E53's 10%: not; between: partly.

    | world model in LeWM's planner + cost | success | closest D, median |
    | - | - | - |
    | LeWM's own encoder + predictor | 70% | |
    | ours: bring-up (our predictor, D 16) | 30% | 2.52 |
    | ours: E53 100k (our predictor) | 10% | 2.94 |
    | ours + LeWM's predictor design, our Adam (pred, 40k) | 10% (2/20) | 2.11 |
    | ours + LeWM's predictor design, LeWM's optimiser (pred2, 40k) | 0% (0/20) | 4.33 |

    - **By the rule: LeWM's predictor design is not a large part of our gap** (pred 10% = E53's 10%; pred2 0%).
    - LeWM's optimiser with only 40k steps hurts (lr 6x lower, decayed to 0): LeWM trains ~140k steps.
    - Joint training means these test the predictor design together with what it does to our encoder; one seed each.
    - Left from the bisection: the encoder (ViT at higher resolution) or the whole recipe; both need a cloud GPU
      (`docs/CLOUD-GPU.md`).

24. **Cloud GPU bring-up and smoke test (2026-12-09, the learner: RunPod).** Why: item 23 leaves the encoder (ViT at
    224 px, LeWM's recipe, ~100x our CNN's arithmetic) or the whole recipe; the M1 (~0.23 TFLOPS) is too slow for either.
    How-to and scripts: `docs/CLOUD-GPU.md`, `experiments/compute/cloud_setup.sh`, `cloud_smoke.py`, `pusht_data.py`;
    log `out/cloud/smoke_20261209/setup.log`. RunPod On-Demand, 1x RTX 4090 24 GB ($0.89/h), PyTorch 2.8.0 template
    (torch 2.8.0+cu129, Python 3.12.3); code upload 193 KB; data rebuilt on the Pod from its seeds; tests; then 200 timed
    steps (after 20 warm-up) of the item 14 setting (`e53_sigreg.py pred`: CNN 64 px, LeWM's predictor, LeWM's SIGReg 0.09,
    batch 128, D 192, fs 1). Rule (set before): speed-up = M1 s per step / cloud s per step >= 5: the GPU is used properly,
    plan the ViT runs with the measured price per step; < 5: find out why first.

    | check | result |
    | - | - |
    | tests on torch 2.8 | 66 passed, 1 skipped (gym-pusht not installed) |
    | s per step | **0.0357** (M1 0.275): **7.7x** |
    | peak GPU memory | 0.76 GB of 24 |
    | data fingerprint (md5 of frames, states, actions), cloud | explore_s0 724209a3..., held_s777 2dfb1913... |
    | same, Mac | explore_s0 2833c397..., held_s777 10f7e285... |

    - **By the rule: passes (7.7x).** A 40k-step run of this setting: ~24 min, ~$0.36 (M1 ~3 h). Session cost under $0.50.
    - 62 GFLOP per step / 0.0357 s = 1.7 TFLOPS, ~2% of the card: overhead-bound (small steps, batches cut in Python), so
      this speed-up does not predict the ViT's.
    - **The data differs between machines.** The Mac rebuilds held_s777 bit-identical to its cache (every state, move and
      pixel), also with the cloud's numpy 2.5.4: not a stale cache, not the numpy version, so the machine (x86 vs ARM;
      contact physics amplifies last-digit rounding). Size of the difference unknown (Pod terminated first). Rule (the
      learner; the home network is too slow to move data files): data is built where it is used; cloud numbers are
      treated like another seed; for effects near seed-to-seed spread the control is rerun on the cloud.
    - Since: device helper `jepa/tools/device.py` (e52_data.py picked the CPU on the cloud; e53_sigreg.py's torch.mps
      calls would crash); run guards (nan, stall, time ceiling, Pod self-stop) and a watcher from the Mac, tested only
      locally with a fake run so far (`docs/CLOUD-GPU.md` section 6). Next: the first real cloud run verifies the
      self-stop and the watcher over SSH.
25. **Cloud run tools verified on a real Pod (2026-12-09, the learner: "spin up a new pod to verify").** RunPod RTX 2000
    Ada 16 GB ($0.24/h; the 4090 was out of capacity; same GPU generation), same template, no volume; ~10 min, ~$0.03.
    Rule (set before): passes if the watcher's local copy is byte-identical to the Pod's log after an early stop, the run
    ends with a USER STOP line, and the Pod stops itself within 1 min of an AUTOSTOP=1 run's end.

    | check | result |
    | - | - |
    | runpodctl and the Pod id present (setup step 1) | yes |
    | smoke test (item 24's setting), RTX 2000 Ada | 0.0415 s per step (4090: 0.0357; M1: 0.275), 6.6x |
    | `e53_sigreg.py run` on cuda via `jepa/tools/device.py` | 0.018 s per step (M1 0.125); step 2k: pusher R2 0.76, dims 45.3 (Mac E53: 0.76, 46.1) |
    | data fingerprints | identical to the first Pod's (724209a3..., 2dfb1913...) |
    | watcher over SSH | log copied home, md5 identical to the Pod's; GPU 85-92% busy, 604 MiB |
    | early stop (`cloud_stop.sh --keep-pod`) | USER STOP line, run ended (code 143), log home |
    | self-stop after `AUTOSTOP=1` (500-step smoke run) | the Pod stopped itself (website: Stopped; SSH refused); not immediate, delay not measured |

    - **By the rule: the watcher and early stop pass; the self-stop works but its timing is unmeasured,** and it beat the
      watcher: the short run's log was wiped with the stopped Pod (no volume). Fix: `cloud_run.sh` waits AUTOSTOP_DELAY
      (180 s) before the stop, and logs "POD STOP in 180 s" (not yet re-tested; the next AUTOSTOP run shows both times).
    - Cloud data is reproducible across Pods (same x86 build): the machine rule of item 24 is Mac vs cloud only.
    - For our small CNN, the cheap card is the better buy (16% slower at 27% of the price): overhead-bound (item 24).
    - "GPU busy %" = time the GPU runs anything, not the share of its arithmetic (85-92% busy at ~2% of the arithmetic).
26. **Self-stop re-test with the 180 s wait (2026-12-09, the learner: test before reporting back).** RTX 2000 Ada
    ($0.24/h), no volume, ~10 min, ~$0.04: setup with `AUTOSTOP=1`, then a 500-step smoke run; watcher every 30 s from
    the Mac; a probe every 10 s timing when the Pod stops answering. Rule (set before): pass if the Mac's copy has
    RUN EXIT code 0, "POD STOP in 180 s" and the POD STOP line, and the Pod stops within 1 min after the wait.

    | time (UTC) | event |
    | - | - |
    | 14:06:24 | run ends (RUN EXIT code 0), "POD STOP in 180 s" written |
    | 14:07 | watcher has both lines on the Mac, ends with DONE |
    | 14:09:24 | the wait ends, the Pod is told to stop |
    | 14:09:36 | SSH refused (the Pod stopped; website: Stopped) |

    - **By the rule: the results reach the Mac before the stop, and the Pod stops <= ~12 s after the wait; the POD STOP
      line itself is not on the Mac.** That part of the rule was mis-set: the line is written seconds before the shutdown,
      which no 10-30 s poll can catch. Verdict: overnight self-stop is ready (result lines home, ~3 min of extra billing).
    - Setup was slower on this Pod (explore_s0 built in 127 s vs 52 s; shared CPUs vary by machine); smoke test
      0.0464 s per step (item 25's Pod: 0.0415): same card, ~10% spread between machines. Fingerprints identical again.
    - Launching a background job over SSH returns at once when wrapped in a subshell: `ssh -n ... '(setsid nohup ... &)'`.
27. **ViT speed test on the cheap card (2026-12-09, the learner).** `experiments/compute/vit_speed.py` (new `FrameViT` in
    `jepa/models/encoders.py`), RunPod RTX 2000 Ada (16 GB), torch 2.8, E53 pred setting (LeWM's predictor, batch 128 x 4
    frames, D 192), synthetic frames, 30 timed steps after 5 warm-up; run while the 224 px data built on the CPU.

    | encoder | fp32 s/step | bf16 s/step | h per 100k steps (best) | GPU GB | encoder params |
    | - | - | - | - | - | - |
    | our CNN, 64 px | 0.039 | 0.032 | 0.9 | 0.7 | 4.8 M |
    | our CNN, 224 px (unpooled head) | 0.284 | 0.181 | 5.0 | 3.6 | 52 M |
    | **LeWM's ViT-tiny, 224 px, patch 14** | out of memory | **0.773** | **21.5** | 11.3 | 6.3 M |
    | ViT 12 x 192, 64 px, patch 8 | 0.447 | 0.205 | 5.7 | 3.2 | 6.2 M |
    | ViT 6 x 192, 64 px, patch 8 | 0.240 | 0.115 | 3.2 | 1.8 | 3.5 M |

    - LeWM's encoder at LeWM's ~140k steps: ~30 h on this card (~$7), bf16 only (fp32 does not fit 16 GB).
    - The M1 ran ViT 6 x 192 at 64 px in 16.5 s/step (local check): ~70x slower than this card in fp32; the Mac was
      swapping (3.7 GB swap used, 4.3 GB GPU memory held), so its number is memory-bound, not a clean speed.
    - bf16 halves ViT time; LeWM trains in bf16 (config precision: bf16).
28. **Resolution test: 64 vs 224 px (2026-12-09/10, the learner; RunPod RTX 2000 Ada).** `experiments/push_t/e53_resolution.py`:
    the E53 setting (our CNN, LeWM's SIGReg 0.09, batch 128, D 192, BatchNorm head, our HistPredictor, Adam 3e-4, seed 0),
    one change: frame size. At 224 px the CNN's 14 x 14 map is averaged to 4 x 4 (`MatrixPool`, exact; the Mac's GPU
    refuses AdaptiveAvgPool2d 14 -> 4), so the head is identical (4.77 M params both). Same states and moves (the 224 px
    frames redrawn from the 64 px data's stored states: explore()'s frames are exactly render(state), checked byte-equal).
    Rule (set before): resolution is a culprit if r224 beats r64 by >= 25 points in either planning arm (full: our encoder
    + predictor; enc_only: simulator futures + our latent cost; both in LeWM's ported planner, item 29), or halves the
    precision probe's T median; not shown if within 10 points and T within 20%. Stop rule added at 20k (before results):
    stop r224 at 20k only if the full arm is already decisive.
    Speeds: r64 0.018 s/step (alone), r224 0.245 s/step (sharing the GPU with r64). Both runs agree with the Mac where
    comparable: r64 40k precision T 28.1 u / angle 9.5 deg / pusher 38.6 u (Mac E53 40k: 27.7 / 9.8 / 38.6).

    | 20k, median (MLP probe) | T position | angle | pusher | linear angle R2 |
    | - | - | - | - | - |
    | r64 | 28.6 u | 12.7 deg | 35.6 u | 0.43 |
    | **r224** | **17.0 u** | **3.7 deg** | **19.9 u** | **0.975** (0.954 already at 4k) |
    | LeWM's latent (item 11) | 6-7 u | 2.2 deg | 10-13 u | |

    | planning at 20k, LeWM's planner, 20 LeWM tasks | full (our encoder + predictor) | enc_only (true futures + our latent cost) |
    | - | - | - |
    | r64 | 5% (closest D 3.68) | **90% (18/20), closest D median 0.07** |
    | r224 | 0% (closest D 2.88) | not run (see below) |
    | references | LeWM 70% | simulator + true D 90% (item 21) |

    - **224 px makes a far better encoder by every probe** (angle 3.4x, pusher 1.8x, T 1.7x: just short of "halved").
    - **But the encoder is not what limits planning: with true futures, our 64 px encoder at 20k already plans at 90%,
      the same as the true distance.** So r224 cannot beat r64 by 25 points there (ceiling); the r224 enc_only arm was
      stopped as unable to change the decision (the learner's rule: don't run what cannot change a decision).
    - **The predictor is the bottleneck:** with our predictor the same encoders plan at 0-5%. This also re-reads item 16:
      its S-latent (20%) ran in our broken loop; in LeWM's loop our latent cost is as good as the truth.
    - Item 11's "64 px is not the limit" holds for planning with true futures, not for probe precision (the angle needs
      the pixels: 3.7 vs 12.7 deg).
    - r224 continues to 40k (rule's step count); full arms at 40k for both arms then.
    - Run notes (method lessons, PLAYBOOK 7): the Pod is 5.1 cores and 28 GB (read the cgroup files; `nproc` and `free`
      show the host); 46 render workers hit the memory limit (44 OOM kills, the first r64 run among them); a run started
      inside an SSH command's `&&` list dies with the connection (use `setsid nohup`, all streams redirected); `pkill -f`
      with a pattern in the same command line kills its own shell; sklearn probes pause GPU training for minutes (probe
      on the GPU or after training); GPU runs of the same seed differ (R2 +-0.05 at 10-20k): treat as seeds.
29. **LeWM's planning loop ported into our code (2026-12-10).** `jepa/planning/cem_lewm.py` (`LeWMCEM`, `to_moves`), from
    stable_worldmodel 0.1.1 (MIT): CEMSolver.solve's loop and the execute-the-whole-plan schedule; no gymnasium/loguru/
    stable_pretraining needed. `experiments/push_t/e53_cem_port_check.py`: two consecutive plans with the same seed are
    identical to the original (max diff 0.0). Reproduces item 22's encoder-only success on task 0 (E53 40k: closest D 0.01).
    `experiments/push_t/e53_res_planning.py` uses it (full / enc_only arms, any encoder checkpoint, cuda or DEV=cpu).
30. **Resolution test, 40k verdict, and two checks of the encoder-only test (2026-12-10, the learner).**
    - r224 40k precision (MLP, median): T 19.5 u, angle 3.9 deg, pusher 21.3 u (20k: 17.0 / 3.7 / 19.9: a plateau).
      Linear angle R2 0.974 from 10k on; prediction mse 0.0137 (10k) -> 0.0075 (40k).
    - Full arm at 40k (LeWM's planner, our encoder + predictor): **r64 5%, r224 5%** (closest D median 2.68 / 2.87).
    - **Verdict by item 28's rule: resolution NOT shown as a planning culprit** (full within 10 points; enc_only r64
      already at the 90% ceiling; probe T 1.4x better, not halved). It is a large win for encoder precision (angle).
    - **Random-encoder control** (the learner: "is the encoder-only test too easy?"): the untrained r64 encoder (seed-0
      init) in the enc_only arm: 1/15 tasks before it was stopped (max 30% even if all remaining had succeeded; rule set
      before: <= 30% -> the trained encoder's 90% is evidence). The T barely moves (e.g. start D 15.1 -> closest 15.04).
      **The encoder-only test discriminates; our trained 64 px latent is a good compass.**
    - **Item 17's predictor test on the 20k checkpoints** (`e53_horizon.py CKPT RES`, now any checkpoint and size):
      r64: imagined T error 28.0 u (k 5) / 104.8 u (k 25) vs "nothing moves" 31.7 / 119.2, plan-ranking rho 0.39 (H 5),
      0.09 (H 25); r224: 37.0 / 109.0 vs 41.5 / 123.2 (its part B hit the 15-min timeout; its probe used 2,000 fit
      frames, so its floor reads 21-30 u). **Our predictor barely imagines the T moving at either size.**
    - Logs: out/cloud/e53_res/ (copied home); checkpoints r64/r224 at 20k home (out/cache/pusht/), 40k on the Pod only.
31. **Our CNN encoder + LeWM's predictor with LeWM's recipe, 64 vs 224 px (2026-12-09/10, the learner: "go for A, run both").**
    `experiments/push_t/e53_lewm_recipe.py`, RunPod RTX 2000 Ada, both arms on one GPU at once, 100k steps each.
    - **Model:** encoder = our CNN (4 conv blocks, width 16 -> 16/32/64/128 channels, stride 2; head Linear -> BatchNorm 2048
      -> GELU -> Linear -> 192 numbers; at 224 px the 14 x 14 map averaged to 4 x 4). Predictor = LeWM's (jepa/models/
      lewm_predictor.py): action encoder (1x1 conv 10 -> 10, Linear 10 -> 768, SiLU, Linear 768 -> 192), transformer of 6
      blocks (AdaLN-zero conditioning on the action embedding, 16 heads of 64, MLP 2048, dropout 0.1), output projector
      (Linear 192 -> 2048, BatchNorm, GELU, Linear 2048 -> 192); 11.7 M parameters.
    - **Recipe copied from LeWM:** history 3, frameskip 5 (one predictor step = 5 moves = 10 numbers), 4-frame windows,
      loss on all 3 next frames, AdamW 5e-5, weight decay 1e-3, warm-up 1% then cosine to 0, bf16, batch 128, SIGReg 0.09,
      gradient clip 1.0. **Not copied (found after the run, 2026-12-10, le-wm train.py + utils.py):** LeWM z-scores the moves
      with the data's mean and std per dimension (ours: divided by 100) and normalises pixels with ImageNet mean and std
      (ours: divided by 255). Data: our exploration (600 episodes), not expert demonstrations.
    - Speeds: A (64 px) 0.059 s/step, B (224 px) 0.353 s/step (both sharing the GPU while both ran).
    - Rule (set before): full planning arm >= 40% at 100k -> LeWM's predictor recipe works with our encoder; <= 15% -> not.
    - **Move-usage check** (`e53_action_use.py`: median squared latent error of the next-latent prediction with the real
      moves, zero moves, shuffled moves, and "copy the last latent"; a predictor that uses the moves: real << zero):

      | checkpoint | real | zero | shuffled | copy |
      | - | - | - | - | - |
      | A 25k / 50k / 100k | 30.9 / 33.5 / 34.7 | 51.6 / 55.6 / 56.8 | 83.4 / 86.1 / 80.6 | 51.4 / 56.6 / 55.8 |
      | B 25k / 50k / 100k | 12.0 / 13.5 / 15.0 | 150.7 / 150.0 / 148.9 | 208.9 / 206.9 / 197.2 | 155.8 / 156.6 / 151.6 |
      | our HistPredictor, E53-setting r64 20k (same check, frameskip 1) | 2.12 | 2.07 | 2.69 | 2.25 |

      Compare within a row only (different latents and step lengths). **LeWM's predictor uses the moves; ours does not.**
    - **Planning** (LeWM's planner, 20 LeWM tasks; full = our encoder + this predictor; enc_only = true futures + our
      latent cost):

      | | 25k | 50k | 100k |
      | - | - | - | - |
      | A full | 15% (D 3.97) | 10% (3.22) | 10% (3.77) |
      | B full | **30% (D 2.11)** | 10% (6.68) | 10% (10.04) |
      | A enc_only | | | 60% (12/20), D 0.10 |

      (D = median over tasks of the closest approach to the goal, in success units: < 1 is success.)
    - **Encoder probes at 100k** (median error; linear probe each 10k flat from ~20k on):

      | | T position | angle | pusher |
      | - | - | - | - |
      | A (MLP probe) | 38.8 u | 48.7 deg (linear R2 -0.05) | 33.8 u |
      | B (MLP / linear) | 40.8 u | 61.3 deg (linear R2 0.01) | 20.1 / 15.9 u (linear R2 0.98) |
      | E53 setting at 224 px, 40k (item 30) | 19.5 u | 3.9 deg | 21.3 u |

    - **By the rule: LeWM's predictor recipe does not work here** (both 10% at 100k).
    - **The two setups each get half right:** our setup (HistPredictor, Adam 3e-4, frameskip 1) learns a precise encoder and
      a predictor that ignores the moves; this recipe learns a predictor that uses the moves and an encoder that keeps the
      pusher (which the moves predict directly) and loses the T (angle never appears; T 39-41 u). Its compass is worse too
      (enc_only 60% vs 90% for the E53-setting encoder).
    - **B's planning falls as it trains (30 -> 10 -> 10%, closest D 2.1 -> 6.7 -> 10.0) while its prediction error falls**
      (0.017 at 20k -> 0.008 at 100k): lower loss, worse planning.
    - Limits: one seed each; the move and pixel normalisations above were not copied; exploration data, not expert.
    - Run notes: the 25k checkpoints were left on the Pod (no download approved in time) and are lost; logs home in
      out/cloud/e53_lrec/. RunPod showed an "OOM detected" banner after the Pod stopped: the confirmed OOM is from item 28
      (46 render workers); a later one during A's planning (2-3 planning workers while B trained) cannot be ruled out.
32. **Step 0: can our data path and training loop teach our MLP predictor to use the moves? (2026-12-10, the learner).**
    `experiments/push_t/e53_truth_predictor.py`: our HistPredictor (MLP: Linear 20 -> 256, LayerNorm, SiLU, Linear 256 ->
    256, LayerNorm, SiLU, Linear 256 -> 8; output = x_t + correction) trained on the TRUE state (8 numbers: pusher x, y,
    vx, vy, T x, y, cos, sin of the angle, standardised) instead of the latent, with our `windows()` loader and move
    alignment, moves / 100, Adam 3e-4, batch 128, 5,000 steps, CPU, 1 min. Rule (set before): uses the moves if the
    error with real moves < 0.8 x with zero moves; if not, our data path or loop is broken.

    | held-out (400 episodes, 4,000 windows), median | real moves | zero moves | shuffled | copy x_t |
    | - | - | - | - | - |
    | squared error (standardised units) | **0.009** | 1.627 | 2.545 | 0.607 |
    | next pusher position error | **1.2 u** | 19.5 u | | 26.3 u |
    | next T position error | 3.9 u | 4.8 u | | 0.0 u (the T is still in most steps) |

    - **By the rule: it uses the moves (180x lower error).** Our data loader, move alignment and training loop can teach
      this MLP the moves' effect. So the "ignores the moves" failure (items 30-31) comes from what it predicts: the jointly
      trained latent, not from the loop or data. (The joint step, `WorldModel.step`, is not covered: the encoder-side
      parts still need the audit against le-wm/train.py.)
33. **Option 1: feed the moves to our MLP predictor as LeWM does (2026-12-10, the learner: "run both together first").**
    `experiments/push_t/e53_move_input.py`, RunPod RTX 2000 Ada, both arms on one GPU at once, 40k steps, seed 0.
    - **Both arms:** the E53 setting at 64 px (our CNN, width 16, BatchNorm head 2048, D 192, 4.77 M; LeWM's SIGReg 0.09 with
      1024 directions; batch 128; Adam 3e-4; frameskip 1).
      - **ctrl:** our HistPredictor unchanged: cat[z_{t-1}, z_t, a_{t-1}/100, a_t/100] (388) -> Linear 388->256, LayerNorm,
        SiLU, Linear 256->256, LayerNorm, SiLU, Linear 256->192, plus z_t; 216 k.
      - **emb:** `HistEmbPredictor` (jepa/models/predictors.py): each move z-scored with the data's per-dimension mean and std
        (0.0053 / 0.0161, std 0.505 / 0.507 in units of /100), then an action encoder Linear 2->768, SiLU, Linear 768->192;
        MLP input cat[z_{t-1}, z_t, e(a_{t-1}), e(a_t)] (768), first layer 768->256; 463 k. Two changes together (z-scoring,
        embedding), by the learner's choice.
    - Rule (set before): moves USED if real-move error < 0.8 x zero-move error; planning WORKS if >= 40% at 40k, NOT if <= 15%.
    - **Move-usage** (`e53_action_use.py`, 1,000 held-out windows, median squared latent error):

      | | real | zero | ratio real/zero | shuffled | copy |
      | - | - | - | - | - | - |
      | emb 20k | 1.926 | 2.300 | 0.84 | 3.155 | 2.462 |
      | emb 40k | 1.789 | 2.014 | **0.89** | 2.728 | 2.298 |
      | ctrl 20k | 2.047 | 2.037 | 1.00 | 2.476 | 2.225 |
      | ctrl 40k | 1.837 | 1.860 | **0.99** | 2.397 | 2.055 |
      | (item 32, true states) | 0.009 | 1.627 | 0.006 | | |

    - **Planning** (LeWM's planner, 20 LeWM tasks, full arm): emb 5% (D 3.91) at 20k, **10% (2/20, D 2.75)** at 40k; ctrl
      0% (D 3.50), **10% (2/20, D 2.65)**. (D = median over tasks of the closest approach; < 1 = success.)
    - **Encoder** (precision probe, MLP / linear, median): at 40k emb T 27.0 u, angle 9.3 deg, pusher 35.9 u; ctrl 27.7 u,
      8.8 deg, 36.1 u; at 20k within 1 u / 0.5 deg of each other. Training curves the same (angle R2 0.725 vs 0.712 at 40k).
    - **By the rule: moves not used (0.89 > 0.8) and planning not fixed (10% = ctrl).** The move pathway is not the
      bottleneck: embedding the moves buys ~11% lower error with real moves, the encoder learns the same thing, planning the
      same.
    - **Pointer (a hypothesis, not tested):** what a move changes first is the pusher, and this latent reads the pusher to
      ~36 u (median) where a typical move is ~50 u; the LeWM-recipe encoder (item 31) read the pusher to 16-20 u and its
      predictor used the moves strongly (12 vs 151). The predictor may ignore the moves because the latent barely holds
      what they move. E48 (SIGReg ~0.1x) read the pusher to 3.6 u.
    - Limits: one seed; the two changes are not separated (moot: no effect).
    - Run notes: the 20k precision probe (scikit-learn, CPU) ran inside both training loops: GPU idle 23 min (32.6 of 57 min
      logged at < 5%); the 40k probe was moved to the Mac (peak 367 MB). The post-training chain at first piped through
      `grep` (output lost) and a hidden download job failed silently (zsh `$R`); redone with one tmux session per task, a
      terminal tab each. Checkpoints home (md5 equal to the Pod's), Pod stopped right after. Pod time ~1.5 h, ~$0.36.
      Logs: out/cloud/e53_mv/. How to work on the Pod: `docs/CLOUD-GPU.md`, new section.
34. **The pusher lead: does the predictor use the moves where the latent holds the pusher? (2026-12-10, the learner: "test
    the pusher lead").** `experiments/push_t/e53_pusher_lead.py`, Mac CPU/MPS, 9 min, peak 495 MB (`experiments/compute/
    mac_guard.sh`: start at >= 30% free, kill below 15%). No training: 9 saved checkpoints (64 px, our HistPredictor,
    frameskip 1). Pusher error = median |pusher read from z - true| (u) on 4,800 held-out frames, scikit-learn MLP probe
    (2 x 256) fit on 6,600 training frames, pusher only (so a little different from the 6-target precision probe); move
    ratio = median latent error with real / zero moves, 1,000 held-out windows.
    Rule (set before): SUPPORTED if Spearman's rho (pusher error vs ratio, trained checkpoints) >= +0.6 and a checkpoint
    with pusher <= 15 u has ratio <= 0.8; REFUTED if one with pusher <= 15 u has ratio >= 0.95; else inconclusive.

    | checkpoint | pusher error | move ratio | planning (20 LeWM tasks) |
    | - | - | - | - |
    | untrained (E53 setting) | 99.1 u | 0.988 | |
    | **bring-up 30k** (D 16, LayerNorm head, our SIGReg lam 1) | **9.6 u** | **0.046** | 30% (item 23) |
    | E52 bring-up on LeWM's frames 20k (see below) | 97.6 u | 1.143 | |
    | E53 sigreg 20k / 40k / 100k | 40.5 / 51.9 / 66.5 u | 1.036 / 1.026 / 1.081 | 5% at 100k (item 23) |
    | E53 r64 20k (item 28) | 41.8 u | 1.035 | 5% |
    | item 33 ctrl / emb 40k | 53.4 / 51.3 u | 0.989 / 0.888 | 10% / 10% |

    - **By the rule: inconclusive.** rho = +0.595 over the 8 trained checkpoints (just under +0.6); the one checkpoint with a
      precise pusher (bring-up, 9.6 u) uses the moves strongly (ratio 0.046: real-move error 20x lower), so the second
      condition holds and nothing refutes.
    - **What the data show:** two groups, not a slope. The bring-up holds the pusher (9.6 u) and its predictor uses the moves
      (0.046) and plans best of ours (30%). Every E53-setting checkpoint holds the pusher only to 40-67 u (about one typical
      move of ~50 u) and ignores the moves (0.89-1.08); inside that group the order does not matter (rho +0.03). In the E53
      setting the pusher gets *worse* with training (40.5 -> 66.5 u, 20k -> 100k) while the angle gets better (items 8-10).
    - **Not shown:** that the pusher is the cause. The bring-up differs in four ways (D 16, LayerNorm head, SIGReg strength
      ~12x weaker, batch 256), one point carries the result.
    - **Protocol slip (found after the run):** the E52 checkpoint was trained on LeWM-rendered frames and is probed here on
      ours, so its 97.6 u is out of distribution (like untrained); it should not have been in the list. Without it rho =
      +0.39 (still inconclusive; decided after seeing the data, so reported only as a check).

**Update 2026-12-14: E53 is closed.** Its 34 items outgrew its question. Open ends are in STATUS.md; every new question
gets its own entry, from E54 (template: README.md).
