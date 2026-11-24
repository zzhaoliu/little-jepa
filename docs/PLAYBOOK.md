# Playbook: how to build and train these agents (living document)

Started 2026-11-23, at the learner's request: the methods and lessons are the project's real
product (GOALS.md: "a framework: a system of approaches and methods"). The worlds and
experiments are how they are found.

How to use it:
- Each item is a **rule**, **why** (the evidence, with the experiment that taught it), and
  **how** (the tool or test that applies it).
- Add an item whenever an experiment teaches one. Change an item when new evidence contradicts it.
- Background and older details: MILESTONE-1 Part 3 (testing toolkit), MILESTONE-2 Part 4
  (reflection), docs/EXPERIMENTS.md (evidence), docs/KNOBS.md (every setting and whether it was
  checked).

Notation used below: o_t frame, a_t move between o_t and o_{t+1}, s_t true state, z_t latent,
E encoder, P predictor, D latent size, lam SIGReg weight.

---

## 1. Experimental method

1. **Write the rule before running.** A pass/fail threshold in meaningful units (points of
   success, world units), both directions. *Why:* a rule set after seeing results bends to them;
   a one-sided rule missed the opposite effect (E34). *How:* the entry template in
   docs/EXPERIMENTS.md.
2. **One change at a time, with a control.** The control gets the same amount of "something
   else". *Why:* E12 changed two things and couldn't say which mattered; E26/E45's random-data
   control separated "own data" from "more data". *Exception:* bring-up of a new world (section 2),
   where there is no working baseline to change one thing from.
3. **5 seeds x 200 fixed tasks, paired.** Same tasks and planner randomness in every branch.
   Report per-seed numbers. *Why:* seed spread was 5.5 points at 12k steps (E42); a reseed of the
   search alone flips about 40% of failures (E43).
4. **Locate the failing part before building a fix: the swap test.** Replace one part by the
   truth (true physics for the predictor, a critic on the true state for the encoder); whatever
   fixes the failure is the culprit. *Why:* E40 overturned a suspicion four experiments had built
   on. *How:* experiments/swap_near_miss.py, swap_failures_48k.py, state_critic.py.
5. **Find the ceiling before improving a part.** Swapping in the truth shows how much any
   improvement of that part can pay. *Why:* after E44 (perfect perception: 90.4%), improving the
   world model by play could not raise success (E45), and didn't.
6. **Failure anatomy, with the raw measurement stored.** Classify every failure (and keep final
   distance and speed, not only the class). *Why:* "pin" hid "0.002 outside the success line"
   (E44); the 10 failures that did not fit the story were systematic (E44 look, the learner's
   catch). *How:* experiments/failure_analysis.py, final_distance.py.
7. **Rules on failures picked from one system need a control.** Knife-edge failures flip under
   any change (regression to the mean); compare totals. *Why:* E44's first rule fired for the
   wrong reason.
8. **Judge a cost by order, not raw values.** Rank correlation with ties averaged, or the fit
   after rescaling. *Why:* the planner only uses order and margins (E38). *How:*
   `diagnostics.spearman`, `affine_r2`.
9. **Check that the test's line respects what the sensor can resolve.** *Why:* misses of
   0.000-0.006 against a 0.05 radius were below what the camera practically shows (E44, 0.001 =
   1.6% of a pixel's brightness).
10. **Measure on the inputs the system actually chooses.** An optimiser's picks are a biased
    sample. *Why:* random plans looked fine; the plans the search picked did not (E20-E22).
    *How:* compare the chosen plan with a random plan from the same state (contact_exploit.py).
11. **No yes/no verdicts on noisy curves.** Draw a fitted trend and let a person judge.
    *Why:* a 5% threshold flipped at random on a plateau with +-15% checkpoint noise (E42).
12. **One retraining is one draw.** *Why:* E45's control fell below round 0, unexplained.
13. **A result too good to be true gets checked before it is believed.**
14. **Check that an intervention changed what it targets before reading its result.** *Why:* the
    "turning" explorer did not make the T turn more (3.7 vs 3.5 degrees per moved step), so it
    tested nothing about rotation (E49). *How:* the coverage report on the new data first. *Why:* E46's tiny
    prediction error came from an encoder that ignored the images.

## 2. Bringing up a new world or architecture (in this order)

1. **World sheet**: state, action and limits, dynamics of one tick, constraints and where they
   are enforced, what the camera shows and hides, hand numbers, coverage, task and success test
   in world units (MILESTONE-1 Part 4). Check every constraint by running it. *Why:* the
   Push-T pusher is kinematic and left the table in 3.6% of states with relative moves.
2. **Reproduce the reference** if one exists, step by step. *Why:* our Push-T world matches
   gym-pusht to 1e-6 over 240 actions with contact (tests/test_push_t.py), which found the
   reset-order quirk.
3. **Data coverage before training.** Share of moves that change the object, sides touched,
   spread of poses. *Why:* random moves touch the T in 6% of moves, object-directed exploration
   in 49% (push_t_data.coverage_report).
4. **Representability**: train the same architecture SUPERVISED to output the true state. If
   it can't, the self-supervised version won't. *Why:* E46 diagnosis (the CNN reaches R^2 0.96
   for the T position supervised).
5. **Overfit one small batch**: the loss must fall far. *How:* pusht_bringup.py step 1.
5b. **Size the latent and the network at bring-up, not after a failure.** A lower bound from the
   world (the state's dimension), prior art for the starting point (LeWM: D 192, saturating above
   ~184 on Push-T), then a short sweep (e.g. D 16 / 64 / 192 / 512) judged by the state probe;
   pick the knee. *Why:* D = 16 was inherited from the point mass and never checked (KNOBS said
   "never"); "z uses 9.5 of 16 dimensions" looked like spare capacity but isn't a capacity test
   under SIGReg.
6. **Training health while it runs**: units never active per layer, gradient size per module
   and how often clipping fires, SIGReg against its noise floor, z spread.
7. **Is the latent about the world?** Sensitivity to the frames (shuffle them: z must change),
   state probe (linear and small MLP) for EVERY task-relevant variable (the goal's too: here the
   T angle), at each level of the encoder, dimensions used (latent_shape).
8. **Only then** the learning curve with early stopping, the critic, the agent.

## 3. Training neural networks

1. **Training length and learning rate first, then width, then architecture.** *Why:* the
   world model was under-trained for 40 experiments (E41: 3k -> 12k steps, 77 -> 90.6%).
2. **Learning curve on held-out data on every run**, with the error the planner uses (k-step,
   not only one-step). *Why:* one-step error plateaued while the task and the 10-move error kept
   changing (E42). *How:* `diagnostics.WorldModelReport`, `wm.WorldModel.k_step_error`.
3. **Early stopping keeps the best weights** (lowest held-out k-step error), with patience.
4. **Normalisation inside the network, never on a regularised output.** *Why:* LayerNorm on z
   forces every z to length sqrt(D), which an isotropic Gaussian doesn't have: it would fight
   SIGReg. *How:* GroupNorm in conv blocks, LayerNorm in hidden MLP layers (jepa/wm.py).
5. **Activations that can't die** (SiLU) when training from scratch. *Why:* ReLU units died
   (68/97/100/95% per conv layer, E46).
6. **CNNs: lr about 3e-4, gradient clipping at norm 1, logged.** Clipping is a safety net;
   if it fires often, something is wrong.
7. **Full precision until half precision is shown to give the same result.** Half precision
   without loss scaling can round small gradients to zero. (On CUDA: bf16, or fp16 with a
   GradScaler.)
8. **A low prediction error does not mean a useful latent.** Always run the latent checks
   (section 2, item 7).
9. **Benchmark warm**: time steps after a few warm-up steps.
10. **Test whether the predictor's architecture can learn the dynamics from TRUE states** before
    blaming the encoder or the latent. *Why:* an MLP needed 100k steps to learn Push-T contact
    roughly (10-move T error 27 u), and was worse than "nothing moves" at 20k (E47). Width mattered
    little; training length a lot. *How:* experiments/pusht_predictor_states.py.

## 4. JEPA-specific

1. **The target must not be computable from the predictor's inputs without the world.**
   Anything the predictor receives (the move) must not enter the encoder. *Why:* with the move in
   the encoder, z = g(previous move) made prediction trivial, and the images were ignored (E46).
2. **Encode one frame; give the predictor the history.** z_t = E(o_t);
   z^_{t+1} = P(z_{t-1}, z_t, a_{t-1}, a_t). A single frame can only show the scene, so z must
   describe it; velocity comes from the latent pair. Matches DINO-WM and V-JEPA 2-AC.
3. **A residual predictor** (z_t + MLP) makes "nothing changes" the easy default.
4. **Read SIGReg against its noise floor**, not as a raw number. Floor (a true Gaussian sample):
   0.008 at 128 latents, 0.002 at 512, 0.0005 at 2048. About 1-3x the floor: Gaussian-shaped;
   10x or more: clearly not. *Why:* E46's z sat at 30x; z spread looked fine (spread checks
   scale only, SIGReg checks shape). *How:* `wm.latent_shape`.
5. **lam is a knob per world**, measured by the state probe (E1 for the point mass). Too low
   collapses (Push-T lam 0.1: 3 dimensions, e_10 112 at 5k steps); too high loses the dynamic
   content and long-horizon prediction (lam 10: pusher position 0.34-0.43, e_10 1.16) (E47).
6. **Temporal prediction alone may not encode task-relevant static attributes** (neither lam
   nor more contact data fixed it, E47). A feature that
   rarely changes is free to predict whether it is encoded or not; it is only needed where it
   changes what happens next (here: how the T moves under contact). *Why:* Push-T bring-up, the
   T angle was absent at every level of the encoder through 30k steps, while the same CNN learns
   it supervised. *How:* probe every task-relevant variable, at every level (conv features,
   hidden, z), to locate where it is missing.

## 5. Planning and costs

1. **The search exploits model errors.** Measure chosen plans against random plans from the
   same state; watch for stuck loops (the same wrong plan repeated). *Why:* E44 looks 10-11.
   Gradient-based planners exploit even more directly.
2. **"Still" is free against a wall.** A "there and still" cost can't tell braking from being
   held. *Why:* E4, E44.
3. **Goals are sets** (any state where the object is right), not one image. TD learns the
   minimum over the set when the goal description leaves out what doesn't matter (Push-T plan).

## 6. Data

1. **Collect or download: decide by cost.** Learning from others' experience is valuable when
   it is cheaper than collecting it (the learner's principle).
2. **Object-directed exploration for round 0, then play.** *Why:* random moves rarely touch the
   object (Push-T).
3. **Play pays while the world model is the bottleneck**, not after. *Why:* +13 points on the
   under-trained base (E32), about +2 on the trained one (E45).

## 7. Compute

1. **Profile before buying.** *Why:* the M1 GPU gave nothing for tiny MLPs (overhead, not
   arithmetic) and 4-6x for the CNN; parallel runs slowed each other 2.5x (shared memory).
   *How:* experiments/profile_compute.py, profile_cnn.py.
2. **Cache what a seed has computed** (world models, critics).
3. **Cloud:** free credits first to get the workflow running (Modal), then rent for sweeps.
   Upload working files only, never the git history.

## 8. Tool index
- `jepa/diagnostics.py`: rank tests (`avg_rank`, `spearman`, `affine_r2`), `trend`,
  `WorldModelReport` (curves, 1-step and k-step error, early stopping), `input_sensitivity`,
  `state_probe`.
- `jepa/wm.py`: `WorldModel` (step logs gradient sizes and clipping; `dead_units`,
  `k_step_error`), `latent_shape`.
- `jepa/viewer.py`: episode viewer (push by push, the agent's view, plans, values).
- `jepa/push_t_data.py`: `coverage_report`.
- `experiments/pusht_bringup.py`: the bring-up checklist of section 2 for Push-T.
