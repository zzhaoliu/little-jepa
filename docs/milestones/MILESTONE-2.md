# Milestone 2: the Two-Room world, closed (2026-11-21)

> Frozen record of the Two-Room world as it closed (2026-11-21). Paths updated 2026-11-24; content unchanged. Methods now live in docs/PLAYBOOK.md; evidence in docs/experiments/TWO-ROOM.md.

What this page is: what I should take away from the second world before leaving it. Part 1 is
the agent as it stands. Part 2 is the path from 77% to 92%, told as a story of causes. Part 3
is what is left, and why we stop here. Part 4 is the reflection: method lessons and my mistakes.
Part 5 is what carries into the next world.

Where the numbers come from: docs/experiments/ (E30-E45), BOARD.md, docs/KNOBS.md.
Written by Claude with the learner. Two-Room closed by the learner's decision, 2026-11-21.

---

## Part 1. The agent today (91.9% success, 93.7% reached; 5 seeds x 200 tasks)

### 1.1 The world
1. The point-mass table from Milestone 1, plus an inner wall down the middle: a solid band at
   x = 0.5 ± 1/31 (one pixel either side), with a door at y 0.4-0.6. The wall is drawn in the
   frames (shade 0.5); the agent sees it.
2. Collisions: first contact (slab method). The dot stops at the face it touches first and
   slides along it; no tunnelling through corners (`jepa/worlds/point_mass.py`, docs/worlds/TWO-ROOM.md).
3. Tasks: 200 fixed start/goal pairs; about half cross rooms. "Success" = within 0.05 of the
   goal AND speed below 0.05 after 40 pushes.

### 1.2 The parts (what changed since Milestone 1 in bold)

| part | now | evidence |
|---|---|---|
| encoder | MLP, 2 frames + push -> z (16) | width 1024 changed nothing (E41, at 3k) |
| predictor | MLP, hidden 128 | |
| world-model training | **48k steps** (was 3k), lr 1e-3, 30k random records | E41, E42 |
| critic | TD step rule, rest goals, 20k steps, hidden 128 | beat any-moment goals (E34) and QRL (E36-E38) |
| planner | CEM, 300 samples, horizon 10, 5 rounds | 4x samples does nothing (E40, E43) |
| play loop | **not used** in the final agent (round 0 only) | on the 48k base it improves wall imagination, not success (E45) |
| diagnostics | **learning curves (1-step and 10-push held-out error, fitted trend), rank tests for costs** | `jepa/tools/diagnostics.py` |

### 1.3 How good is it, really
1. 91.9% success; across seeds 90.0-95.5%. A reseed of the search alone flips about 40% of
   failures, so single-seed numbers move by 1-2 points.
2. **With perfect perception and perfect imagination** (a critic on the true state, true
   physics; E44), the same recipe gets 90.4%. The learned agent has caught up with its own
   recipe's ceiling.
3. Open goals (more than 0.1 from any wall): 98.5% success.

---

## Part 2. From 77% to 92%: the causes, in the order we found them

1. **E30: the newborn reached only 77%** (point mass: 97.5%), and failed even on same-room
   tasks. Starting from the point-mass weights helped (+6 to +9). *Later shown to be confounded:
   the fine-tuned agent had twice the training steps (Part 5).*
2. **E31: the point-mass encoder is blind in the new world.** The wall stripe throws its z off
   the map (position error 0.039 -> 0.176, velocity gone). Explains the zero-shot 3.6%.
3. **E32: playing helps.** Retraining the world model on my own episodes: 77 -> 92.8% reached.
   Not through more door crossings, but through the states the planner produces: pressing
   along walls, braking near goals.
4. **E33-E39: a long detour through the critic.** The near-goal failures looked like the
   critic's fault.
   - E33: the rest recipe's bias is real but small; letting friction stop the dot is near
     optimal here.
   - E34-E35: goals from any moment undercharge "at the goal but moving", and still collapse
     when learning from own episodes. The cause is hover moments, not the goal recipe.
   - E36-E38: the quasimetric critic (QRL) gets far ordering right and near ordering wrong. No
     tweak (local pairs, link spread, width) fixed it. Parked.
   - E38: judging costs by raw values was invalid; order (rank) and affine fit are the valid
     tests.
   - E39: TD's near-goal ordering creeps up slowly; more critic training adds little.
5. **E40: the swap test overturned it.** With true physics imagining, the same critic and
   search fix 91% of the near-goal failures. The PREDICTOR was the cause, not the critic.
6. **E41: the world model was under-trained all along.** 3k -> 12k steps: 77.0 -> 90.6%. Every
   experiment since E1 had used 3k steps without a learning curve.
7. **E42: 48k steps and lr 1e-3.** 93.7% reached. Longer training mostly buys reliability
   (seed spread 5.5 -> 1.5 points). The one-step learning curve plateaus long before the task
   stops improving: watch the 10-push error instead.
8. **E43: what is left is no longer mainly the predictor.** True physics now fixes 68% (was
   91%); about 40% flip by chance. More search does nothing.
9. **E44 + replay: what is left is the cost meeting the scoring, at walls.** A critic on the
   true state does no better (90.4%). Wall goals (0.045-0.07 from a wall) fail about 27% for
   both, open goals 1.5-3%.
10. **E45: play on the 48k base.** Imagination at the inner wall improves 27% after one round,
    but success stays at 92-93% (+1.9 over a random-data control, not reliable). The world
    model is no longer the limit; E32's +13 came from the under-trained base.

---

## Part 3. What is left, and why we stop here

### 3.1 Anatomy of the 81 failures (1000 tests)

| kind | failures | what it is |
|---|---|---|
| at the goal, still moving a little (speed 0.050-0.095) | 18 | a hair over the speed line; mostly wall goals |
| pressed against a wall 0.05-0.1 from a wall goal | 53 | the wall spot lands just outside the radius |
| stuck on the inner wall, door not found (0.32-0.44 away) | 5 | **systematic:** plans imagined through the wall |
| sliding / dithering at the wall near the door (0.15-0.18 away) | 2 | **systematic:** the same, near the door's corner |
| corner pins 0.08-0.10 from corner goals | 3 | **systematic:** imagination wrong at the corner |

With a success radius of 0.06, success would be 95.1%; with 0.07, 96.0%.

### 3.2 Why the wall goals fail
1. **"For free":** stopping in open space takes work (pushing against your own motion at the
   right moment). Against a wall, the wall stops you: velocity zero without planning.
2. A "there and still" cost cannot tell "still because I braked" from "still because the wall
   holds me". So the spot against the wall next to the goal is cheap.
3. 31 of the 200 goals sit about 0.05 from a wall, the success radius. There, the cheap wall
   spot lands 0.000-0.027 outside the line.
4. The margin is below what the agent can practically see: moving the dot 0.001 changes one
   pixel by 1.6% of full brightness, and the encoder's position readout error is about 0.05.

### 3.3 Why we stop
1. The flaw is specific: one world's geometry, a goal placement at radius distance from walls,
   and a sharp scoring line. It is not a general weakness of the recipe (open goals: 98.5%).
2. Fixing it (a wall-aware cost, or moving goals) would be score-chasing on one quirk.
3. Decided by the learner, 2026-11-20.

### 3.4 But the 10 far misses are systematic (the learner's catch)
1. The learner's hypothesis: sliding along the inner wall, pushing toward the goal, not seeing
   the wall in front. A look confirmed it (`out/real_misses_look.png`).
2. In the door misses, the plan the planner chooses is imagined going straight THROUGH the
   wall; really the dot slides along the face. The imagined plan end is 0.27-0.43 off for the
   whole episode (elsewhere about 0.1).
3. Why the search picks exactly these plans: among 300 plans, the ones imagined through the
   wall look cheapest. An optimizer finds the model's errors that flatter it (E21-E22, rule 3).
   Measured over all 40k pushes: on AVERAGE the chosen plans are no worse-imagined than random
   ones; imagination is only +25% worse at the inner wall. The far misses are the tail made
   persistent: once stuck, the state stops changing and the same wrong plan repeats.
   E45: play cuts the inner-wall imagination error 27% but does not remove the far misses
   (10 -> 8).
4. Only 1% of tests here, but it will grow wherever contact is common (an arm on a table).

---

## Part 4. Reflection

### 4.1 Method lessons (now habits; MILESTONE-1 3.1 holds the full list)
1. **Locate the failing part before building a fix.** The swap test (replace one part by the
   truth) took one run and overturned the suspicion that four experiments (E36-E39) had built on.
2. **Check training length and learning rate before anything else.** The cheapest knob was
   never swept for 40 experiments. Every learned part gets a learning curve
   (`jepa/tools/diagnostics.py`).
3. **Measure what the planner uses.** The one-step error plateaued while the 10-push error and
   the task kept changing.
4. **No yes/no verdicts on noisy curves.** A fixed threshold flips at random on a plateau.
   Draw a fitted trend and let a person judge.
5. **Judge costs by order, not raw values** (rank correlation with ties averaged, affine fit).
6. **Rules on failures picked from one system need a control.** Failures on a knife edge flip
   under any change (regression to the mean). Compare totals (E44).
7. **Store the raw measurement, not only the class.** "Pin" hid "0.002 outside the line".
8. **Check that the test's line respects what the sensor can resolve** before calling a miss a
   failure.
9. **List every knob and whether it was checked** (docs/KNOBS.md). Many defaults were never
   questioned.
10. **Find the ceiling before improving a part.** Swapping a part for the truth (E44) shows
    how much any improvement of it can pay. After E44, improving the world model (E45) could
    not raise success, and it didn't.
11. **One retraining is one draw.** Comparing a branch with a single baseline run mixes the
    effect with draw-to-draw noise (E45's control fell below round 0, unexplained).
12. **Look at the failures that don't fit the story.** 71 of 81 failures were hairline wall
    goals; the other 10 showed a systematic weakness (Part 3.4). The learner's catch.

### 4.2 My mistakes in this world (Claude)
1. The landing-only collision rule (the learner caught it); first contact replaced it.
2. Thresholds set without calibration (E31) and a one-sided rule (E34).
3. A wrong cost estimate for QRL (E36), a toy too easy to show the scale problem, and a fix
   (E37) built on an untested hypothesis.
4. Rank ties broken by list order (E38's first numbers biased).
5. Blaming the critic for near-goal failures for four experiments without a swap test.
6. Never questioning the 3k training steps.
7. A rule on selected failures with no control (E44), and a table that summed to 102% (E44).
8. Overstating what the frames carry ("under one pixel" when the margins were a fifth of a
   pixel and practically invisible).
9. Calling the 10 far misses "small enough to record as open" before looking at them; they
   turned out systematic.
10. Writing table numbers from memory instead of recomputing them (the 102% row).

### 4.3 What the learner's questions changed
- "Time passing is not distance" (critic targets); "verify the diagnosis before the fix" (the
  swap test as a habit); "check capacity" (the knobs list); "standard ML diagnostics" (the
  module); "no single threshold fits every curve" (the trend line); "is 0.05 even visible?"
  (the test-standard lesson); "those 10 failures don't look like quirks" (Part 3.4); "can
  0.001 even be seen?" (sensor limits in practice vs on paper); "is the bottleneck GPU, CPU,
  engine or code?" (the compute profile).

---

## Part 5. Carried into the next world

### 5.1 Open questions (unchecked, possibly wrong)
1. **Transfer (E30):** does starting from the previous world's weights help when total steps
   are matched? Confounded so far.
2. **Play at 48k: answered by E45.** It improves imagination at the wall (-27%) but not
   success (+1.9 over control, not reliable): the world model is no longer the limit here.
   Play matters while the model is the bottleneck. Unexplained: random extra data scored
   below round 0.
3. **The critic from own episodes** collapses (E29, E35: hover moments). Still unsolved.
4. **Multi-step imagination may over-fit after ~20k steps** (one seed: 10-push error creeps up
   while train error falls). Watch it with the new curves.
5. **Never-checked knobs:** planner horizon and warm start, latent size, batch size, most
   critic settings, every architecture family (CNN encoder, residual predictor; KNOBS.md
   section 0).
6. **The search exploits imagination errors at wall contact** (Part 3.4). Candidates: more
   contact data (play: E45 cut the wall imagination error 27% but not the far misses), a model
   that knows its own uncertainty (ensembles), or a cost that distrusts plans through regions
   the model rarely saw. Gradient-based planners would exploit such errors even more directly.
   Hierarchy (H-JEPA) would help the door misses, not the contact physics.
7. **The "free stillness" at walls** will matter more where contact is common (an arm pressing
   on a table). A cost that distinguishes "held still" from "came to rest" may be needed.

### 5.2 Entering the next world: the order
1. Train the world model with the curve on; choose the length from the 10-push trend.
2. Check the success line against what the sensor can resolve.
3. Run the agent; store final distance and speed for every test.
4. On failures: failure anatomy first, then the swap test (predictor, search, critic, encoder),
   then the knobs of the failing part, cheapest first.

### 5.3 Compute (measured 2026-11-21, `out/profile_compute.txt`)
1. One E45 seed alone: world-model training 65%, critic 25%, planning 10%; physics and
   rendering negligible.
2. Five runs in parallel slow each other about 2.5x on the M1 (shared memory, 4 slow cores).
3. The M1 GPU gives no gain at this model size; the networks are too small for a GPU to pay.
4. Now: more fast cores (cloud CPU) help most. Later, with higher resolution and CNN or ViT
   encoders, the work becomes arithmetic and a GPU pays.
5. Rule of thumb: one 5-seed experiment stays on the M1. Rent cores for sweeps (several
   variants x 5 seeds), where the M1 needs a day and a many-core machine about one run's time.

