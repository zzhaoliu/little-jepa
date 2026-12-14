# Playbook: how to build and train these agents (living document)

Started 2026-11-23, at the learner's request: the methods and lessons are the project's real
product (GOALS.md: "a framework: a system of approaches and methods"). The worlds and
experiments are how they are found.

How to use it:
- Each item is a **rule**, **why** (the evidence, with the experiment that taught it), and
  **how** (the tool or test that applies it).
- Add an item whenever an experiment teaches one. Change an item when new evidence contradicts it.
- This file is the ONE home of the method rules. The milestones' toolkit and reflection
  sections (MILESTONE-1 Part 3, MILESTONE-2 Part 4) are frozen snapshots of how the rules stood
  then; evidence is in docs/experiments/, settings in docs/KNOBS.md.

Notation used below: o_t frame, a_t move between o_t and o_{t+1}, s_t true state, z_t latent,
E encoder, P predictor, D latent size, lam SIGReg weight.

---

## 1. Experimental method

1. **Write the rule before running.** A pass/fail threshold in meaningful units (points of
   success, world units), both directions. *Why:* a rule set after seeing results bends to them;
   a one-sided rule missed the opposite effect (E34). *How:* the entry template in
   docs/experiments/.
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
   on. *How:* experiments/two_room/swap_near_miss.py, swap_failures_48k.py, state_critic.py.
5. **Find the ceiling before improving a part.** Swapping in the truth shows how much any
   improvement of that part can pay. *Why:* after E44 (perfect perception: 90.4%), improving the
   world model by play could not raise success (E45), and didn't.
6. **Failure anatomy, with the raw measurement stored.** Classify every failure (and keep final
   distance and speed, not only the class). *Why:* "pin" hid "0.002 outside the success line"
   (E44); the 10 failures that did not fit the story were systematic (E44 look, the learner's
   catch). *How:* experiments/two_room/failure_analysis.py, final_distance.py.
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
13. **A result too good to be true gets checked before it is believed.** *Why:* E46's tiny
    prediction error came from an encoder that ignored the images.
14. **Check that an intervention changed what it targets before reading its result.** *Why:* the
    "turning" explorer did not make the T turn more (3.7 vs 3.5 degrees per moved step), so it
    tested nothing about rotation (E49). *How:* the coverage report on the new data first.
15a. **A held-out comparison must differ ONLY in being held out.** Same preprocessing (decoder,
    resizing), same normalisation statistics (the training data's), same protocol. *Why:*
    DINO-WM's converted frames move LeWM's latents by a quarter of one move's change (cause unknown),
    and their eval.py computes its action statistics from the file it evaluates, so another file
    silently changes them (here by 1% of std, small) (E50 part 3). *How:* a control set of SEEN
    episodes through the same pipeline; save the statistics with the weights.
15b. **Find the independent unit before splitting or counting.** *Why:* E50 part 2 split LeWM's
    "episodes" at random, but they are 185 demonstrations x 101 replays, so the test set was
    leaked; R^2 fell 0.914 -> 0.875. *How:* count distinct start states and lengths first.
15c. **Before running, compute the interval width you can expect, and check the rule can decide.**
    *Why:* E50 part 3's rule (0 and 10 points) met a half-width of about 7, so any observed gap from
    3 to 7 was inconclusive by construction; it came out at 6.2. *How:* estimate the spread across the
    independent units from a pilot or an earlier run; if the rule cannot decide, change the design
    or accept "inconclusive" beforehand.
15d. **A determinism claim needs a fresh process, and the place of the FIRST difference.** *Why:* E50 called
    the run repeatable after one repeat in one process; E51 found 1.4% flips, from the simulator's leftover start state,
    not the planner (bit-identical). *How:* save intermediate products and compare stage by stage; the first stage that
    differs is the cause.
15e. **Check a flag is not automatic, and its rule is not degenerate.** *Why:* E51 flagged prediction error in failures, but
    with equal low imagined cost, failing forces it; and a 90th-percentile threshold on a measure that is 0 for 98% of
    successes is 0. *How:* ask what value the flag must take if the module were innocent; add a same-task reference (recorded
    moves) whose outcome did not select it.
15f. **Report an error next to the error of a constant guess on the same test set.** *Why:* E52's model had a median angle
    error of 18 deg on LeWM's frames, which looked like information; guessing the mean gave 15 deg there (angles cluster at
    the goal), and R^2 was 0.02. *How:* print both; prefer R^2 or a skill score when test sets differ.
15. **Every diagnosis needs a control.** *Why:* E14 concluded "the predictor fails at the wall"
    without comparing with open space; E15 withdrew it.
16. **Test where the failure happens, including who picks the inputs.** A check under easier
    conditions can pass while the real case fails. *Why:* 1-step checks of random pushes (E15)
    and 10-step checks of random plans (E20) looked fine; the failure lived in the plans the
    search picked (E21).
17. **Calibrate a rule's threshold on the known-good case first.** *Why:* E31's bar of 0.025 was
    below the probe's own error at home (0.04), so it failed while the effect was 4x the margin.
18. **Stop a rabbit hole once you can name the mechanism and a fix direction.** Record it as
    open and move on.
19. **No score-chasing.** Bigger settings (resolution, width) only to verify a hypothesis, not
    to raise a number (the learner's rule; 32x32 kept in the point-mass worlds).
20. **List every knob and whether it was ever checked** (docs/KNOBS.md). *Why:* the 3k training
    steps went unquestioned for 40 experiments (E41).

### Diagnosis order when an agent fails in a world
1. Is the world model alive and about the world? (training health, sensitivity to the frames,
   state probe for every task-relevant variable; section 2 items 6-7)
2. Swap test: true physics + true cost. Still failing: the planner or the task.
3. True physics + learned cost, then learned physics + true cost: which half breaks?
4. Failure anatomy and an episode look (jepa/tools/viewer.py) on the failing group only.
5. For the guilty part: profile it at the failing states; if the search is involved, measure
   flattery (chosen vs random plans).
6. Fix one thing, rerun with a control, compare paired.

### Questions and the test that answers each

| question | test | first used |
|---|---|---|
| Is the encoder alive (not collapsed)? | z spread and SIGReg vs its noise floor while training; a near-zero loss can hide collapse | E1, E2, E46 |
| Does z depend on the frames at all? | `input_sensitivity`: shuffle the frames, z must change | E46 |
| Does z know quantity X? | `state_probe`: linear and small MLP read-out of X on held-out frames, R^2 | E1, E15, bring-up |
| Is latent distance a usable ruler? | latent vs true distance, map pictures, over training | E6-E8 |
| Which part causes the failure? | swap with the truth (true physics, true pushes-to-go) | E4, E10, E19, E25, E40, E44 |
| What do the failures look like? | failure anatomy (reached / pinned / far / other, by task type), raw final distance stored | E10, E44 |
| What happens inside a failure? | the episode push by push (viewer) | E14, E17, E44 |
| Is the cost honest where it matters? | critic profile: value vs distance at the states in question | E18, E29 |
| Does the search exploit the model? | flattery: real minus imagined cost of the chosen plan vs a random plan | E20, E21, E26 |
| Did a fix work for the right reason? | a mechanism measurement next to the score | E26 |
| How many dimensions does z use? | `latent_shape` (jepa/models/world_model.py) | E48 |
| How precisely does z hold the pusher, T and angle? | `precision` in e53_sigreg.py: median probe error in units and degrees | E51, E53 |
| Does the predictor use the move? | e53_action_use.py: error with real, zero and shuffled moves, and copying | E53 item 31 |
| Does imagined error grow with the horizon? | e53_horizon.py: open-loop rollout vs "nothing moves" | E53 item 17 |
| Encoder, predictor or planner? | one real part at a time: true futures + our encoder (e53_res_planning.py `enc_only`), true states + our predictor (e53_truth_predictor.py), true physics + true distance (e53_sim_swap.py) | E53 items 16, 28, 32 |
| Does the latent cost order states like the true distance? | e53_cost_geometry.py: rank correlation per goal | E53 item 15 |
| What does the cost look like around an expert plan? Does the planner converge, and how do samples and rounds matter? | not built | |
| Is the model surprised by impossible events? | not built | |

## 2. Bringing up a new world or architecture (in this order)

1. **World sheet**: state, action and limits, dynamics of one tick, constraints and where they
   are enforced, what the camera shows and hides, hand numbers, coverage, task and success test
   in world units (MILESTONE-1 Part 4). Check every constraint by running it. *Why:* the
   Push-T pusher is kinematic and left the table in 3.6% of states with relative moves.
2. **Reproduce the reference** if one exists, step by step, **from its source code, not its
   paper**: protocol details live in code. *Why:* our "LeWM protocol" evaluation executed 5 moves
   per plan and used held-out tasks; their code executes all 25 and draws tasks from the training
   episodes; it also never clips actions (docs/explainers/LEWM.md, 2026-11-25). *Why:* our Push-T world matches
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
   SIGReg. *How:* GroupNorm in conv blocks, LayerNorm in hidden MLP layers (jepa/models/world_model.py).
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
    little; training length a lot. *How:* experiments/push_t/pusht_predictor_states.py.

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
7. **When copying a loss term from a paper or codebase, compare its VALUE on the same input, not its weight.** The weight
   only means something together with the term's normalisation. *Why:* LeWM's SIGReg multiplies by the batch size, so
   its weight 0.09 equals our lam about 12; E48 copied "0.1" and tested a regulariser ~120x weaker, and its "latent size
   is not the cause" was confounded for two weeks. At the real strength the angle started to appear (E53 item 7).
   *How:* evaluate both implementations on one fixed z (a Gaussian, a squashed one, a low-dimensional one) and take
   the ratio; numpy, seconds.
8. **When swapping in a component from another codebase, bring its training recipe with it, or name the gap as a
   confound before the run.** A component's settings (learning rate, warm-up, optimiser) are tuned to it. *Why:* E53
   item 14 ran LeWM's transformer predictor with our Adam 3e-4 and no warm-up (LeWM: AdamW 5e-5, warm-up); it failed,
   but the failure cannot be pinned on the predictor, so the run answered a narrower question than intended. *How:*
   list the component's own optimiser settings next to ours in the proposal; if they differ, either copy them or state
   the confound and its follow-up test in the rule.
9. **To find which module fails, swap a module for the truth; don't infer it from a global statistic.** *Why:* E53
   item 15 found the latent cost barely ranks far states (rank correlation 0.06), which suggested the cost; item 16
   swapped the simulator in for the predictor and the same cost steered as well as the true distance (closest D 1.40
   vs 1.53). The planner compares candidates from ONE start, so only the local order matters. *How:* the simulator
   swap (`experiments/push_t/e53_sim_swap.py`): futures from the simulator, score true or latent; read the closest
   approach as well as success.
10. **Validate each module against the reference implementation with an oracle, before blaming the learned parts.**
   *Why:* for weeks every planning failure was read as a model failure; E53 item 21 ran LeWM's own solver on our
   simulator with the true score and got 90% where our loop got 30%: our planner itself was the first bottleneck.
   *How:* oracle world model (the simulator) + true score in our loop AND in the reference loop
   (`experiments/push_t/e53_sim_swap.py`, `e53_lewm_solver.py`); they must agree before model work is judged by planning.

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
4. **Same seed, same code is not the same data on another machine: compare runs made on the same machine.** *Why:* Push-T
   rebuilt from seed 777 on an x86 cloud GPU machine gave a different fingerprint from the ARM Mac, while the Mac rebuilt
   its own cache bit-identical, also with the cloud's numpy (2026-12-09); last-digit rounding differs by machine and
   contact physics amplifies it. *How:* `experiments/compute/pusht_data.py` prints an md5 fingerprint per file; compare
   before trusting a rebuild; where moving files is too costly (slow network), keep compared runs on one machine:
   rerun the control there.

## 7. Compute

1. **Profile before buying.** *Why:* the M1 GPU gave nothing for tiny MLPs (overhead, not
   arithmetic) and 4-6x for the CNN; parallel runs slowed each other 2.5x (shared memory).
   *How:* experiments/compute/profile_compute.py, profile_cnn.py.
2. **Cache what a seed has computed** (world models, critics).
3. **Cloud: script the setup, smoke-test, then rent by the hour; keep nothing on the machine.** *Why:* the first RunPod
   session (2026-12-09, RTX 4090) rebuilt code, packages, data and tests in ~5 min from a 193 KB upload, so a persistent
   volume or a stopped Pod saved ~3 min for a monthly fee; a 200-step smoke test (7.7x the M1, under $0.50 all in)
   gave the price per step before any long run. Free credits were not worth the setup time (the learner's call).
   *How:* `docs/CLOUD-GPU.md`, `experiments/compute/cloud_setup.sh`, `cloud_smoke.py`. Upload working files only
   (never `.git`, `reading/`, `papers/`, `out/`); results home, then Terminate.
4. **Save and probe on the last step of a run, not only on multiples of the probe interval.** *Why:* E53's lowlr2 ran
   85k -> 105k with a probe every 2k; 105k is not a multiple, so the final probe and checkpoint were skipped and the planning
   step failed on a missing file. *How:* `if s % every == 0 or s == last`.
5. **A tiny model cannot fill a big GPU.** *Why:* our E53 model (62 GFLOP per step) ran at 0.0357 s per step on an RTX
   4090: about 1.7 TFLOPS, 2% of the card; launching small GPU steps and cutting batches in Python cost more than the
   maths. *How:* compute s per step x arithmetic per step before expecting a card's headline speed-up; the GPU usage
   log (`nvidia-smi ... -l 2`) shows the waiting on runs longer than a few seconds.
6. **Read a rented machine's real limits from its control groups, size workers to them, and check for memory kills after
   each stage.** *Why:* E53 item 28: `nproc` said 48 cores and `free` 251 GB (the host); the Pod had 5.1 cores and 28 GB.
   46 render workers hit the limit: 44 kills, one of them a training run. *How:* `/sys/fs/cgroup/cpu/cpu.cfs_quota_us`
   / `cfs_period_us` (cores), `memory.limit_in_bytes`, `memory.oom_control` (its `oom_kill` count: read it after each
   stage); workers <= cores - 1, each worker's memory x workers < limit - running jobs.
7. **Start Pod jobs fully detached and never kill by a pattern your own command contains.** *Why:* E53 item 28: a run
   started inside an SSH command's `&` list died with the connection; `pkill -f "data\(224"` killed the SSH shell that
   carried the pattern (twice). *How:* `setsid nohup CMD > log 2>&1 < /dev/null &`; kill by process id.
8. **For a run over ~2 h, measure s/step on the candidate cards first and pick the cheapest per run.** *Why:* cost of a
   run = hours x price; a card 3.7x the price is cheaper if it is > 3.7x faster (RTX 4090 vs RTX 2000 Ada), which depends
   on whether the step waits on the GPU or on the CPU (E53 item 31: 224 px at 0.353 s/step = 9.8 h on the cheap card).
   *How:* 200 steps per card, with the GPU usage log: near 100% busy = GPU-bound (a bigger card helps).
9. **Before each run, name the decision it changes and what you would do under each outcome; skip it if none.** *Why:*
   E53 item 28: four planning arms queued at once where two decided; the 224 px encoder-only arm could not beat a ceiling
   already reached (stopped). *How:* one line in the proposal: "decides X: outcome a -> do P, outcome b -> do Q".
10. **On a rented GPU, keep CPU-only work (sklearn probes, planning) out of the training loop, and watch GPU use, not only
   completion.** *Why:* E53 item 33: the precision probe (sklearn MLP, CPU) ran inside both training scripts at 20k; the GPU
   sat at 0% for ~20 min while I watched only for "done"; the learner saw it on the RunPod page. *How:* save the checkpoint
   and probe it after training (or in a separate CPU process); the watcher also reads the GPU log and reports 0% for > 2 min.
11. **Work on a rented machine as in a local terminal: one task, one tmux session, one live tab; unfiltered output, a copy
   to a log for home.** *Why:* E53 item 33: a `grep` in the chain threw away every non-result line; a hidden wait-and-download
   job failed silently for 20 min (zsh does not split a command held in `$R`); the learner, watching the RunPod page, saw the
   idle GPU before I did. *How:* `docs/CLOUD-GPU.md`, "How to work on the Pod"; results home and checked (md5), then stop
   the Pod in the same step.

## 8. Organising a project worked on with an agent (2026-11-24)

1. **Sort information by how long it stays true, and give each fact one home.** Stable
   (goals, methods, design, world sheets: kept current), current state (one page, overwritten),
   knowledge (conclusions with a status and evidence), log (append-only), frozen records
   (milestones, retired designs). Everywhere else links to the home. *Why:* the method rules
   lived in five places and drifted apart; the "one page" board grew to 430 lines because the
   state was appended, not overwritten; several docs went stale without saying so (README,
   the Push-T spec's "nothing built yet"). *How:* CLAUDE.md's table and after-experiment checklist.
2. **Archive what is useful context; leave detail to git.** A closed chapter becomes a frozen,
   dated file a reader can find; past versions of living files stay in git history only.
3. **An agent entry file (CLAUDE.md)** holds the read order, the working rules and the
   checklists, so they survive the agent's context being summarised. Private details never go
   in it (it is committed).
4. **Code by component, not by world or by experiment.** Packages are the kinds of parts
   (worlds, data, models, planning, evaluation, tools); inside one, a generic piece is named by
   its job, a world-specific one by its world. Experiment scripts live in a folder per world.
   *Why:* `brain.py` mixed encoders, predictors, SIGReg and the planner, while `push_t_data.py`
   and `plan_eval.py` were cut by world, so the same kind of part (two CEMs, two encoder
   families) sat in different places.
5. **Changing someone else's repo: keep upstream untouched and write down why.** A local branch
   (`main` = upstream), a `# LOCAL:` comment on every changed line, a `LOCAL-CHANGES.md` (what,
   why, the issue that motivates it, and every run), and a lock file of the exact environment.
   Git keeps WHAT changed; only the notes keep WHY. *Why:* the June copy of le-wm had four
   unexplained edits that the learner could no longer reconstruct, so it was abandoned for a
   fresh clone (2026-11-27). *How:* `~/Projects/le-wm/LOCAL-CHANGES.md`.
6. **Read the issue tracker before debugging someone else's code.** *Why:* every failure of a
   fresh le-wm install (transformers 5 renames, missing hdf5plugin, the .lance name, stale README)
   was already diagnosed there, with fixes (2026-11-26).
7. **Move code without changing names**: a move then needs only import-line rewrites, checked
   automatically (every imported name resolves; tests pass). Don't merge working code behind
   closed results that can't cheaply be rerun.

## 9. Tool index
- `jepa/tools/diagnostics.py`: rank tests (`avg_rank`, `spearman`, `affine_r2`), `trend`,
  `WorldModelReport` (curves, 1-step and k-step error, early stopping), `input_sensitivity`,
  `state_probe`.
- `jepa/models/world_model.py`: `WorldModel` (step logs gradient sizes and clipping; `dead_units`,
  `k_step_error`), `latent_shape`.
- `jepa/tools/viewer.py`: episode viewer (push by push, the agent's view, plans, values).
- `jepa/data/push_t.py`: `coverage_report`.
- `experiments/push_t/pusht_bringup.py`: the bring-up checklist of section 2 for Push-T.
