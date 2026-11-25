# Milestone 1: the point-mass world, almost solved (2026-11-17)

> Frozen record of the point-mass world as it closed (2026-11-17). Paths updated 2026-11-24; content unchanged. Methods now live in docs/PLAYBOOK.md; evidence in docs/experiments/POINT-MASS.md.

What this page is: everything I should understand before leaving the first world. Part 1 is
the agent as it stands, part by part. Part 2 is the TD critic in slow motion, with real numbers
from seed 0. Part 3 is the testing toolkit (methods I can reuse in any world). Part 4 is how to
enter a new world without going blind.

Where the numbers come from: docs/experiments/ (E1-E29) and `experiments/point_mass/td_example.py`
(log: `out/td_example.log`).

---

## Part 1. The agent today (E29 branch A: 99.5% reached, 95.9% reached AND still)

### 1.1 The world (what the agent does NOT see)
1. A dot on a 1x1 table. State = position (x, y) and velocity (vx, vy).
2. One tick: `v = 0.8 v + 0.1 a`, then `p = p + 0.1 v`. Friction keeps 80% of the speed per tick.
3. A push `a` is a 2D vector, each part between -1 and +1, held for 5 ticks. One push from
   rest moves the dot about 0.12 and leaves it moving at about 0.34 (table in 2.2).
4. Walls: if a step would leave the table, the dot is clipped to the edge and that axis's speed
   is set to 0 (`jepa/worlds/point_mass.py:36`). That is the only constraint.
5. The agent sees 32x32 pictures: a soft blob at the dot's position.
6. A task: start still somewhere, end "there AND still" (within 0.05, speed below 0.05),
   40 pushes allowed.

### 1.2 The parts, in the order data flows

| # | Part | Input -> output | Size | Trained on | Loss |
|---|---|---|---|---|---|
| 1 | Encoder | 2 frames (before, after) + the previous push -> z (16 numbers) | MLP 2050 -> 256 -> 16 | 30k random records + own episodes | prediction + SIGReg |
| 2 | Predictor | (z, push) -> next z | MLP 18 -> 128 -> 16 | same | MSE to the next z |
| 3 | Critic | (z here, z goal) -> pushes to go | MLP 32 -> 128 -> 128 -> 1 | 3000 random walks with rests | TD (Part 2) |
| 4 | Planner | z now, z goal -> one push | CEM: 300 plans x 10 pushes x 5 rounds | not trained | sum of critic over the 10 imagined steps |
| 5 | Loop | play 200 practice tasks -> add the episodes -> retrain parts 1-2 | 3 rounds | | |

Why each part looks this way, in one line each:
1. Two frames, because one frame shows no velocity. The push, because two frames only give the
   average velocity over 5 ticks (E1 probe).
2. One-step training. Chains and ensembles didn't help (E23a, E24).
3. A learned "pushes to go" score, because latent distance is a bad ruler. The map folds, and the
   wall gives stillness for free (E6-E10). TD beat counted labels on the same data (E28).
4. CEM settings: start spread 0.5 (E4). Sum over steps, so arriving early is cheaper.
5. The world model learns where the planner actually goes (E26, mental model 6).

### 1.3 One push of the running agent, start to end
1. Look: frames (previous, now) + last push -> encoder -> z_now. The goal picture, twice, with
   a zero push -> z_goal (done once per task).
2. Think: CEM draws 300 sequences of 10 pushes. The predictor imagines each one: 10 z's.
3. Score: each imagined z gets the critic's "pushes to go". A plan's cost is their sum.
4. Keep the best 30, refit the sampling distribution, repeat 5 times.
5. Act: send only the first push of the best plan. Then look again (replan every push).

---

## Part 2. The TD critic, slowly

### 2.1 What it has to answer
1. Question: "from this picture, how many pushes until I am at the goal picture and still?"
2. Nobody gives it that number. It must make it from its own records.
3. Records: 3000 random walks of 30 pushes. Sometimes a walk RESTS: 3 zero pushes in a row.
   After a rest the dot is still (friction removes the speed). I know a rest happened from my
   own pushes, no sensor needed.
4. Every moment right after a rest can serve as a goal: "there and still" is guaranteed.
5. One training example = a moment i of a walk, the real next moment i+1, and a rested
   moment j later in the same walk (the goal).

### 2.1b The dataset, exactly (seed 0)
- Walks: states (3000 walks, 31 moments, 4 numbers), pushes (3000, 30, 2). Each walk starts at a
  random spot with a random speed. Before each push, a 15% chance starts a REST of 3 zero
  pushes. Rests happen anywhere in a walk, not only at the end (only 15% of walks end in one).
- Encoded once, before training: z (3000, 30, 16), z of moment t = encoder(frames t-1 and t,
  push t-1). z_goal (3000, 30, 16), z_goal of moment t = encoder(frame t twice, zero push):
  the "there, still" format the agent gets for a real task.
- Goal moments: any moment right after 3 zero pushes. 12,726 of them, 4.2 per walk. The dot's
  speed there is at most 0.025, so they are truly still.
- One walk (walk 0, part):

  | moment | push that led here | position | speed | goal? |
  |---|---|---|---|---|
  | 8 | (-0.44, -0.24) | (0.95, 0.64) | 0.216 | |
  | 9 | (0, 0) | (0.91, 0.60) | 0.071 | |
  | 10 | (0, 0) | (0.90, 0.58) | 0.023 | |
  | 11 | (0, 0) | (0.89, 0.58) | 0.008 | GOAL |
  | 12 | (+0.20, -0.19) | (0.91, 0.56) | 0.095 | |
  | ... | | | | |
  | 20-23 | (0, 0) x4 | (1.00, 0.77) | 0.005 -> 0.000 | GOAL x4 |

- One training example = (z of moment i, z of moment i+1, z_goal of goal moment j, "is i = j?"),
  with j drawn from the goal moments and i drawn uniformly from 1..j of the same walk.
  E.g. j = 11, i = 8. 9% of examples have i = j (target 0). A batch = 1024 such examples.
- Moments 20-23 show the weakness of 2.7.5: with j = 23 and i = 21 the dot is already there and
  still, yet only i = j counts as 0. Walks rarely hover like this; the agent's own episodes do.

### 2.1c Training, step by step
The step rule is a TRAINING rule. At planning time the critic is just a function CEM calls on
imagined z's.
1. Step 0: the critic is a random network; it outputs about 0 for everything. The slow copy is
   the same network.
2. Steps 1-400: targets = 0 where i = j, and 1 + (about 0, clamped at 0) = about 1 everywhere
   else. So it learns "0 at the goal, 1 elsewhere" (table 2.3, first row).
3. Step 400, first refresh: the slow copy now says "about 1, a bit less at the goal".
   Candidates that land near the goal now score lower than the others, so targets become
   1 + (lower) for states one push from the goal and about 2 for the rest.
4. Each refresh repeats this one push further out (rows 1200, 2000 of the table: ceilings of
   ~3, then ~4.7).
5. Every step: draw a batch -> compute targets with the slow copy (no gradient) -> squared
   error between critic(z_i, z_goal) and target -> one Adam step on the critic only.
   The encoder and predictor are frozen.

### 2.2 The step rule on ONE example (real numbers, seed 0)
The dot is still at (0.30, 0.50). The goal: still at (0.50, 0.50), 0.20 to the right.

1. Rule: pushes to go HERE = 1 + (pushes to go after the BEST next push).
   The "1" is the push I am about to spend.
2. Which next pushes do I try? In training: the real next moment of the walk, the zero push
   ("stay"), and 7 random pushes, imagined by the predictor. Below, 8 hand-picked pushes,
   so you can read them:

   | candidate | push | real next (x, y) | real speed | critic's pushes to go from there |
   |---|---|---|---|---|
   | stay | (0, 0) | (0.300, 0.500) | 0.000 | 5.64 |
   | **full right** | (+1, 0) | (0.416, 0.500) | 0.336 | **3.04** |
   | half right | (+0.5, 0) | (0.358, 0.500) | 0.168 | 4.86 |
   | up-right | (+0.7, +0.7) | (0.381, 0.581) | 0.333 | 5.05 |
   | up | (0, +1) | (0.300, 0.616) | 0.336 | 5.87 |
   | full left | (-1, 0) | (0.184, 0.500) | 0.336 | 7.04 |
   | down-left | (-0.3, -0.8) | (0.265, 0.408) | 0.287 | 6.27 |
   | small up-right | (+0.2, +0.4) | (0.323, 0.546) | 0.150 | 5.29 |

3. The best candidate is "full right": 3.04. So the target for HERE is 1 + 3.04 = 4.04.
4. The critic is trained (plain squared error) to move its answer for HERE toward that target.
5. The scores on the right come from a SLOW COPY of the critic, refreshed every 400 steps.
   Reason: if the target came from the same network that is being changed, the target would
   move every time I step toward it (chasing my own tail).
6. Notice: the critic's own answer for HERE is 5.63, not 4.04. In training, the 7 random pushes
   rarely include anything as good as "full right" exactly. So the critic learns the pushes to
   go of a mover who picks the best of 8 RANDOM tries, not of a perfect mover. That makes it
   pessimistic (see 2.4).

### 2.3 How the values form: news travels backward one push per refresh
1. At the start, the critic knows only one fact for sure: at the goal moment itself (i = j),
   pushes to go = 0.
2. After the first refresh, states ONE push from a goal can see a candidate worth ~0, so they
   learn ~1.
3. After the next refresh, states two pushes away see a candidate worth ~1, and learn ~2.
   And so on: each refresh carries the news one push further back.
4. Measured (mean over 300 goals; still dot at distance d from a still goal):

   | after step | d = 0 | 0.05 | 0.10 | 0.20 | 0.30 | 0.50 | 0.70 |
   |---|---|---|---|---|---|---|---|
   | 400 | 0.77 | 0.80 | 0.84 | 0.91 | 0.96 | 1.00 | 1.02 |
   | 1200 | 0.86 | 2.14 | 2.48 | 2.78 | 2.87 | 2.93 | 2.96 |
   | 2000 | 0.59 | 2.59 | 3.57 | 4.39 | 4.57 | 4.69 | 4.73 |
   | 4000 | 0.47 | 3.13 | 4.31 | 5.15 | 5.80 | 6.73 | 7.21 |
   | 20000 | 0.62 | 4.34 | 5.26 | 5.66 | 6.18 | 7.06 | 7.55 |
   | **truth** (fewest pushes, brute force) | 0 | 2 | 2 | 3 | 3 | 4 | 5 |

5. Read the rows top to bottom: after 400 steps everything is ~1. After 1200 steps it is ~3
   (a ceiling at about the number of refreshes so far). By 4000 steps the far values have caught
   up, and later steps only polish.
6. With 20000 steps there are 50 refreshes, so news can travel at most ~50 pushes. Enough for
   tasks of 5-10 pushes here. Not automatically enough for a maze where a task takes 100 pushes.

### 2.4 What it learned, honestly
1. **The order is right**: farther is always worse, every row in 2.3 rises left to right.
2. **The numbers are too high** by about 2-3 pushes (4.3 vs 2 at d = 0.05; 7.6 vs 5 at
   d = 0.7). Cause: the best of 8 random pushes (2.2 point 6).
3. **The planner only needs the order.** It compares plans. A constant offset is added equally
   to every plan's sum, so it changes nothing. That is why a wrong-in-number critic still gives
   99.5%.
4. **The shape near the goal is a deep, narrow pit**: 0.6 at the goal, 4.3 just 0.05 away, then
   a gentle slope. The pit is what rewards stopping EXACTLY (stillness 84.9 -> 95.5%, E28).
5. **At the goal itself it says ~0.6, not 0.** The rule says 0 only at the exact rested moment.
   Very similar pictures are taught "1 + something", and the network averages the two.
6. **Two opposite biases.** The min over 8 imagined candidates picks lucky errors (optimizer's
   curse: too LOW). Random candidates miss the best push (too HIGH). Here the second one wins.

### 2.5 Why it beat the counted labels (E13 -> E28)
1. A counted label ("this walk took 7 pushes from i to j") counts the walk's detours. A random
   walk wanders, so the label is the time of a drunk walk.
2. The step rule asks, at every step, "what if I had done the best thing instead?". Detours
   drop out: the walk is only used for where it was, not for how it moved on.
3. "Stay" is always a candidate. So "already here and still" is always valued, and stopping
   exactly is learned. Counted labels only knew stillness at rest moments.
4. Same data, same network: 89.9 -> 97.5% reached (E28).

### 2.6 What it costs
- **Training:** 20000 steps x 1024 examples x 9 candidates = 184 M critic evaluations
  + 164 M predictor calls. 90-140 s on the M1 (8 threads). About half of every E29 run.
- **Planning:** 300 plans x 10 steps x 5 rounds = 15000 critic calls per push, per task.
- **Data:** none extra. It reuses the walks and the predictor it already has.

### 2.7 How far it generalizes (what will break first, and where)
1. **Bigger action spaces.** 8 random pushes cover a 2D push well. For a 6-joint arm, 8 random
   tries cover almost nothing, so the pessimism of 2.4.2 grows. Fix directions: more candidates,
   or a small search instead of random ones.
2. **Long tasks.** News travels about one push per refresh (2.3). A 100-push maze task needs at
   least 100 refreshes, and errors add up along the chain. This is the natural entry point for
   hierarchy: a higher level counts in bigger steps, so its chains are short.
3. **It needs goal moments in its data.** Here the rests give them for free. In a maze, random
   walks rarely pass the door, so few goals lie on the other side (the next test).
4. **It needs a one-step-accurate predictor** for the imagined candidates. E26's loop helps here.
5. **Own episodes break it today** (E29 B). The data gives "0" only at the exact rested end
   moment, so "already there but hovering" is taught as far. Still open, carried to the maze.

---

## Part 3. The testing toolkit (reuse in any world)

### 3.1 Habits for every comparison
1. 200 fixed tasks (seed 123) x 5 seeds. Report per-seed numbers, not only the mean.
2. Paired: both branches get the same tasks and the same planner randomness (`torch.manual_seed(0)`
   in `run`), so differences aren't luck.
3. The pass/drop rule is written BEFORE the run, with a threshold in meaningful units
   (points of success, pushes).
4. One change at a time. A CONTROL branch gets the same amount of the "something else" (E26:
   same number of records, but random, to separate "my own states" from "more data").
5. Stopping rule: stop a rabbit hole once I can name the mechanism and a fix direction.
6. (Added after E38-E41.) Before building on a learned part, check its training length and
   width. 4x JEPA steps took 77 -> 90.6% (E41). This was never swept for 40 experiments.
7. (Added after E40.) Before fixing a part, run a SWAP test that replaces it with the truth.
   E40 showed the near misses came from the predictor, after three experiments chased the
   critic.
8. (Added after E38.) Judge a cost by order, not raw values: rank correlation with ties
   averaged, or the fit after rescaling. The planner only uses order and relative margins.

### 3.2 Questions and the test that answers each

| Question | Test | Where first used |
|---|---|---|
| Is the encoder alive (not collapsed)? | Watch the spread of z during training. A near-zero loss can hide collapse. | E1, E2 |
| Does z KNOW quantity X? | Linear probe: a straight-line read-out of X from z, on fresh data. | E1, E15 |
| Is latent distance a usable ruler? | Latent vs true distance, map pictures; does more training help or hurt? | E6-E8 |
| Which PART causes the failure? | **Swap with the truth**: true physics instead of the predictor, true pushes-to-go instead of the critic. Whatever fixes it is the culprit. | E4, E10, E11, E19, E25 |
| What do the failures look like? | Failure taxonomy: reached / pinned / far miss / other, split by wall vs centre goal, long vs short. Plus "reached AND still". | E10, `eval.score` |
| What happens inside a failure? | Look at episodes push by push (positions, pushes, critic values). | E14, E17 |
| Is the cost honest WHERE IT MATTERS? | Critic profile: value vs distance (still / moving), at the states in question. | E18, E29 look, `td_example` |
| Does the search exploit the model? | **Flattery**: critic on the REAL path of the chosen plan minus on its IMAGINED path. Measured on the plans the search picks, not on random ones. | E20, E21, E26 |
| Did a fix work for the right reason? | Mechanism check next to the score (E26: pins fell AND wall flattery fell). | E26 |

### 3.3 The diagnosis order when a new world fails
1. Is the world model alive and informative? (spread of z, probe)
2. Swap test: true physics + true cost. If it still fails, the planner/search is the problem.
3. True physics + learned cost, then learned physics + true cost: which half breaks?
4. Taxonomy + episode look on the failing group only.
5. For the guilty part: profile it at the failing states, and check flattery if the search is
   involved.
6. Fix one thing, rerun with a control, compare paired.

### 3.4 Compute habits
- Cache what a seed has already computed: `round0(seed)` in `experiments/point_mass/td_critic.py`
  (out/cache/, reload verified identical).
- 5 seeds as 5 parallel processes at 1 thread each (faster than 1 process at 8 threads).
- Time the stages before a long run. TD training is about half of every run.

---

## Part 4. Entering a new world without going blind

Before training anything in a new world, write its **world sheet**, and write the step function
myself:
1. **State**: what numbers fully describe it (point mass: x, y, vx, vy).
2. **Action**: what I can push, and the limits.
3. **Dynamics**: the update equations of one tick, and how many ticks one action is held.
4. **Constraints and how they are enforced**: clipping, collision, joint limits. Each one is a
   line of code I can point to.
5. **What the camera shows** and what it hides (one frame hides velocity).
6. **Hand numbers**: one full push from rest moves how far, how fast; how many pushes to cross
   the space (point mass: about 0.12 per push, 5 pushes for 0.7).
7. **Coverage map**: where random walks go (a heat map) and where they never go. That map
   predicts what the world model and the critic will NOT know.
8. **Task definition and success test**, in world units.

Only then: train, and run the toolkit of Part 3.
