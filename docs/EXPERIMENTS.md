# Experiments log

Every experiment: the question, why it matters, what was done (plain words), the result, and
what I concluded. Newest at the bottom. Scripts are in `experiments/` (run from the repo
folder with `PYTHONPATH=. .venv/bin/python experiments/<name>.py`). Single seed unless stated,
so results are hints, not laws.

**Warning (2026-11-04):** with 20 tasks, a score naturally varies by about ±2 tasks from luck
alone (binomial noise at ~80% success). So differences like 15 vs 17 or 16 vs 17 below are
NOT evidence. Only big gaps (0 vs 16, 13 vs 20) are. Fix: an evaluation with many more
tasks, several training seeds, and results split by task type.

## Entry template (from E30 on; older entries keep their format)

1. **Problem seen**: what went wrong, with numbers and the experiment that showed it.
2. **Suspected cause**: the root-cause guess and the evidence for it so far.
3. **Proposed change or test**, and **my prediction** (written before running).
4. **Rule set before running**: pass / drop / stop, in meaningful units.
5. **What was done**: design, branches and controls, seeds x tasks, run time.
6. **Result**: numbers, per seed where it matters.
7. **Conclusion**: verdict against the rule; what is now settled, what stays open; next step.
8. **Method lesson** (only if there is one): what I'd do differently in any project.

A diagnosis entry may stop at 2 (it ends with a cause). A fix entry starts from a known cause.

## Method rules (learned the hard way)

1. **Enough tasks and seeds.** 200 fixed tasks, 5 training seeds for any comparison (E10, E13).
2. **One change at a time.** E12 changed the critic's input AND the IC at once and could not
   say which one caused the drop.
3. **Test under the conditions where the failure happens.** A check run under easier or
   different conditions can pass while the real case fails. E15 checked 1-step imagination of
   RANDOM pushes; E20 checked 10-step imagination of RANDOM plans. Both looked fine. The
   failure lives in the plans the SEARCH picks (E21), and an optimizer's picks are a biased
   sample: they are chosen exactly where the model's errors flatter them. So reproduce the
   failing situation first, including who chooses the inputs, then measure there.
   (Same spirit as "train like you use it", applied to diagnosis.)
4. **Every diagnosis needs a control.** E14 concluded "the predictor fails at the wall"
   without comparing to open space; E15 withdrew it.
5. **Thresholds in units that mean something** (pushes, world distance), not latent units.

"Reached" = the dot's TRUE position ends within 0.05 of the goal. E4-E9 use 20 fixed goals
(world seed 7); from E10 on, 200 fixed tasks from `jepa/eval.py` (seed 123).

## Terms (read this first)

**Who plans.** Every agent here plans the same way: CEM imagines many sequences of pushes,
gives each imagined state a COST, and picks the sequence with the lowest total cost (summed over
the imagined steps). Only two things vary between experiments:

- _what it imagines with_: the **oracle** uses the true state and true physics (`world.step`);
  the **learned** agent uses z from its encoder and imagines with its learned predictor.
- _what the cost is_ (below).

**Costs** (the score of one imagined state, compared with the goal):

- **Euclidean cost**: squared difference between the imagined state and the goal state, summed
  over its numbers. For the oracle: (x, y, vx, vy) vs (goal x, goal y, 0, 0). For the learned
  agent: the 16 numbers of z vs z_goal ("latent distance"). Needs no training.
- **Critic cost** (TC): a small neural network that takes (state here, goal) and outputs ONE
  number: its estimate of "how many more pushes until I have arrived". The planner calls the
  network; nothing is counted at planning time.

**Intrinsic cost (IC)**: a fixed rule, never trained, that says only "arrived or not":
IC = 0 if arrived, 1 otherwise (one push spent). "Arrived" = within 0.05 of the goal AND
speed < 0.05 ("there and still"). The critic is trained to predict the SUM of future IC, i.e.
the number of 1s still to pay = pushes until arrival.

- **true-state IC** (E11): arrival judged from the true state.
- **latent IC** (E12): arrival judged from z: latent distance to the goal observation below a
  threshold (thr), calibrated as the typical latent distance of a 0.05 position offset.

**How the critic is trained** (it starts as a random network, outputting garbage):

1. _Explore_: random walks (3000 walks x 30 random pushes), recorded.
2. _Make examples_ (code with loops/conditions, on the recorded walks): pick a moment j where
   the walk was arrived-and-still at some spot; that spot becomes a goal. Pick an earlier moment
   i in the same walk. Search forward from i for the FIRST moment the walk satisfies IC for that
   goal. Label = that moment - i (pushes). This is hindsight relabeling: "where I ended up
   becomes a goal I did reach".
3. _Supervised learning_: the network sees (state at i, goal) -> must output the label.
   It learns to generalise to states and goals that were never in the walks.

- **"critic (MSE)"** = trained with plain squared error. Learns roughly the AVERAGE label.
- **"critic (asymmetric)"** = trained with a weighted squared error: when the network says MORE
  pushes than the label, the error counts 0.9; when it says fewer, 0.1. Overestimating is 9x
  costlier, so it settles near the LOW end of the labels: closer to "fewest pushes".
- Neither is guaranteed to give the true MINIMUM: a random walk's first arrival is only an
  upper bound. The exact minimum needs the step rule (Q-learning, see IDEAS / chat 2026-10-30).
- "MSE" in a critic's name is about how the NETWORK was trained, not about the planner's cost.

**Score columns** (all out of the same tasks, judged by the TRUE final state):

- **all**: % of tasks reached. **wall goal** / **centre goal**: % reached among tasks whose goal
  is within 0.1 of a wall (70 tasks) / not (130). **long** / **short**: start-goal distance
  above / below 0.5.
- **pinned**: missed, dot pressed against a wall. **far miss**: ended > 0.3 from the goal.
  **other miss**: missed, neither pinned nor far (close but not within 0.05).
- **reached AND still**: reached and speed < 0.05 (the IC's meaning of arrived).
- **cross-table**: rows = task type (WHERE the goal is), columns = outcome (HOW it ended); each
  row sums to 100%.

---

## E1. Which SIGReg weight λ? (2026-10-28) `experiments/lam_sweep.py`

- **Question:** context notes said λ = 10; I doubted it. Which λ makes z hold the true state?
- **Done:** trained encoder + predictor on point-mass data (2 frames + previous push) with
  λ = 0, 0.1, 1, 10, 10000; then a linear probe from z to the true x, y, vx, vy (R², 1 = perfect).
- **Result:** λ=0: collapse (x R² .04). λ=0.1: velocity only. **λ=1: x .98 y .98 vx .94 vy .88.**
  λ=10: x .90 y .80. λ=10000: z is a perfect Gaussian but position mostly gone (x .32 y .10).
- **Concluded:** start with λ = 1. Too small collapses, too big turns z into noise.

## E2. Does a near-zero loss mean success? (2026-10-28, toy, no script)

- **Question:** without SIGReg (λ = 0), what does the encoder do?
- **Done:** tiny encoder + predictor on random data, gradients through both branches.
- **Result:** loss 0.000008, but the spread of z across inputs fell to 0.008 (collapse to a constant).
- **Concluded:** always log the spread of z next to the loss (now `z_spread` in `agent.train`).

## E3. Can the look of the world change after training? (2026-10-28, toy, no script)

- **Done:** a pixel→(x, y) network trained on blob_px = 1, tested on fatter blobs.
- **Result:** error 0.001 (same blob) → 0.9 (blob 2) → 2.2 (blob 3; the world is only 0..1 wide).
- **Concluded:** never change render settings after training (convention 5).

## E4. Is the planner able to reach goals at all? Oracle CEM (2026-10-29) `experiments/oracle_variants.py`

- **Question:** before any learning, give CEM the TRUE state and TRUE physics. Its score is the
  best this planner can do; failures here are the planner's or the cost's fault, not the encoder's.
- **Result:** baseline 13/20, misses PINNED AT WALLS. Start std 0.5 (my idea): 16/20. Cost on
  position only: 16/20. Both: **20/20**. More search (1000 samples, 10 rounds): still 16/20.
  Cost only at the final step: 0/20.
- **Concluded:** the cost is wrong, not the search: the goal says "still" (v = 0) and the wall
  gives v = 0 for free (reward hacking). Final-step-only cost procrastinates under MPC (the goal
  is always "10 steps from now"). Adopted `init_std = 0.5`. Position-only cost is not available
  to the learned agent (z mixes velocity in), so the full cost stays.

## E5. First full run: train, probe, 20 goals (2026-10-29) `experiments/run.py`

- **Result:** probe x .99 y .99 vx .92 vy .85. **15/20 reached.** 4 misses pinned at walls;
  **3 misses ~1.0 away** (the far side of the table). Agent believed it arrived: 0/20 (the 0.1
  latent threshold is far too strict: the 15 hits end at latent distance 0.12-0.99, misses ≥ 3.8).
- **Concluded:** encoder works from pixels; but something new causes far misses.

## E6. Why the 3 far misses? Paths + latent map (2026-10-29) `run.py` trace, `experiments/latent_map.py`

- **Question:** my hypothesis: "near a wall" is a strong concept, so positions near opposite
  walls look close in latent space, creating a false valley far from the goal.
- **Done:** plotted the 3 paths; then for 4 goals colored the whole table by latent distance
  ("how close does each spot look to the goal?", dot standing still).
- **Result:** all 3 goals sat next to a side wall; each dot drove to the OPPOSITE wall and was
  pinned there. True distance went up while latent distance went down. Latent distance:
  wall-to-wall 4.40 < wall-to-middle 5.63. Maps: a bright RIDGE between goal and a false
  VALLEY at the opposite wall. Centre goals: a clean bowl.
- **Concluded:** hypothesis confirmed. JEPA's loss is prediction; nothing asks latent distance
  to equal physical distance. -> CORE QUESTION in IDEAS.md.

## E7. How does the map form during training? (2026-10-30) `experiments/map_forming.py`

- **Done:** retrained with snapshots of the latent map (4 goals) at 46 moments -> `out/map_forming.gif`.
- **Result:** step 0 random noise; step 15 smooth blobs; step 70 "left half vs right half";
  **step 430 clean bowls, no ridge**; step 3000 the ridge and false valley appear.
- **Concluded:** the fold forms LATE (the wall concept is refined last).

## E8. Does that show in behavior? Training length vs score (2026-10-30) `experiments/steps_vs_score.py`

- **Result:** 70 steps 0/20; 200: 16/20; **430: 17/20, no far misses**; 1000: 15/20;
  3000: 15/20 with 3 far misses.
- **Concluded:** the prediction loss keeps improving while planning geometry gets worse. But
  "train less" is NOT a fix: in reality there is no map to tell when to stop.

## E9. A learned ruler ("pushes needed") on TRUE states (2026-10-30) `experiments/ruler_true_state.py`

- **Question:** if the cost were "how many pushes until I'm really there" instead of straight-line
  distance, would the wall trap go away? Tested with true states + oracle first, so the encoder
  can't be blamed.
- **Done:** 3000 random walks of 30 pushes. Every pair (s_i, s_j), j > i, becomes a training
  example: input (s_i, s_j with v = 0), label j − i pushes (hindsight relabeling). A small
  network learns it with MSE. CEM (oracle predictor) uses it as the cost.
- **Result:** ruler error plateaus at MSE ≈ 28-31. The unit is pushes², so typical error
  ≈ √28 ≈ 5 pushes (labels range 1..30). Oracle: Euclidean 16/20 (4 at walls) → ruler 17/20 (2 at walls).
- **Concluded:** small gain. The labels are the problem: a random walk takes detours, so the
  same (here, there) gets labels like 3 and 20; MSE learns their AVERAGE. A planner needs the
  MINIMUM. Next: a loss/training rule that learns the minimum.

## E10. The honest baseline: 200 fixed tasks, 3 seeds (2026-11-04) `experiments/eval_baseline.py`, `eval.py`

- **Question:** with enough tasks to beat the ±2 noise, how good are we really, and WHERE do we fail?
- **Done:** 200 fixed start/goal pairs (both still, seed 123). Oracle (true state + true physics,
  same CEM, full Euclidean cost on x, y, vx, vy) once; learned agent trained from scratch with
  3 seeds. Scored by true distance < 0.05, split by: goal within 0.1 of a wall (70 tasks) vs
  centre (130); start-goal distance > 0.5 "long" (105) vs "short" (95).
- **Result:**

  |                   | all        | wall goal  | centre goal | long       | short      | pinned at wall | far miss > 0.3 |
  | ----------------- | ---------- | ---------- | ----------- | ---------- | ---------- | -------------- | -------------- |
  | oracle            | 75.0%      | 52.9%      | 86.9%       | 67.6%      | 83.2%      | 25.0%          | 0.0%           |
  | learned (3 seeds) | 79.0 ± 1.8 | 62.4 ± 4.4 | 87.9 ± 0.7  | 72.7 ± 4.0 | 86.0 ± 1.8 | 7.8 ± 1.7      | 5.8 ± 1.5      |

- **Concluded:**
  - **The learned agent beats the oracle** (79 vs 75). Perfect knowledge + a wrong cost loses to
    imperfect knowledge + a less-wrong cost. Every oracle miss is a wall pin (25%): with true
    state, velocity counts fully in the cost, so the "v = 0 at the wall" hack is strongest.
  - The learned agent pins less (7.8%) but has a NEW failure the oracle never has: far misses
    (5.8%), i.e. the folded map (E6).
  - **Wall goals are the weak spot for both** (53% / 62%); centre goals are fine (~87%).
  - The cost is the bottleneck: even perfect knowledge tops out at 75% with this cost.
    -> next: an honest cost (intrinsic cost + trained critic).

## E11. Intrinsic cost + trained critic, on TRUE states (oracle) (2026-11-04) `experiments/critic_true_state.py`

- **Question:** if the planner's cost counts "pushes until arrived-and-still" instead of
  straight-line distance, do the oracle's wall pins (E10: 25%) go away?
- **Done:** IC (fixed): 0 if within 0.05 of the goal AND speed < 0.05, else 1 (my choice (b):
  "reach and stay"). TC (trained): from 3000 random walks (true states), goal = a moment the
  walk was nearly still (5645 such moments), start = any earlier moment; label = pushes until
  the walk FIRST satisfies IC. Two critics on the same data: plain MSE (learns the average)
  and asymmetric (overestimates cost 9x, leans to the minimum). Plugged into the oracle's CEM
  as the per-step cost (new `CEM(cost=...)` slot). 200 eval tasks.
- **Result:**

  Oracle = true state + true physics in every row; only the planner's cost differs.

  | oracle's cost                       | all       | wall goal | centre goal | pinned   | reached AND still |
  | ----------------------------------- | --------- | --------- | ----------- | -------- | ----------------- |
  | Euclidean (E10)                     | 75.0%     | 52.9%     | 86.9%       | 25.0%    | 72.5%             |
  | critic trained with plain MSE       | 94.5%     | 84.3%     | **100%**    | 2.5%     | 78.0%             |
  | critic trained with asymmetric loss | **96.0%** | **88.6%** | **100%**    | **1.5%** | **84.0%**         |

  Asymmetric critic predicts 4.4 pushes on average vs labels 7.4 (it leans low, as intended).

- **Concluded:**
  - **The cost was the bottleneck.** Same planner, same physics: 75% -> 96%. Wall pins 25% -> 1.5%.
    Centre goals: 100%.
  - Even the MSE critic works well here, unlike E9's ruler (17/20). Difference: E9 labeled ANY
    later moment (j - i, full of detours); here the label is the FIRST time the walk arrives,
    which removes most detours. Asymmetric vs MSE (96 vs 94.5) is within noise (±1.5%), but
    "reached AND still" improves (78 -> 84).
  - Remaining misses are wall goals ("other miss" 7%: near but not within 0.05).
  - Next: the same critic on LEARNED z (pixels only). Does it survive the folded map?

## E12. Intrinsic cost + critic in LATENT space, pixels only, 3 seeds (2026-11-04) `experiments/critic_latent.py`

- **Question:** does E11's fix survive without true states? IC judged in latent space, critic on z.
- **Done:** per seed: train JEPA (as E10); calibrate IC threshold thr = median latent distance of a
  0.05 position offset (both still; ~0.6-0.7); encode 3000 random walks; goals = moments where the
  walk IS arrived at its own still-goal (pixel-only check; ~2000 per seed); label = pushes until
  latent distance first < thr; asymmetric critic on (z_here, z_goal); CEM imagines with the
  learned predictor, scores with the critic. Same 200 tasks; compared with Euclidean latent cost.
- **Result (3 seeds):**

  Learned agent (pixels only) in both rows. Row 2 uses a LATENT IC (arrival judged from z), and
  the critic sees z. NOTE: two things changed at once (critic's input AND how arrival is judged),
  so this experiment cannot tell which one caused the centre-goal drop.

  | learned agent's cost                | all        | wall goal      | centre goal    | pinned | far miss | other miss (centre) | reached AND still |
  | ----------------------------------- | ---------- | -------------- | -------------- | ------ | -------- | ------------------- | ----------------- |
  | Euclidean latent                    | 78.0 ± 2.9 | 61.9 ± 8.8     | **86.7** ± 1.3 | 8.2    | 5.7      | 12.3                | **71.2**          |
  | critic (asymmetric) on z, latent IC | 77.2 ± 1.2 | **72.9** ± 3.5 | 79.5 ± 3.1     | 7.0    | **0.5**  | 19.2                | 64.8              |

- **Concluded:**
  - **The critic fixed the folded map:** far misses 5.7% -> 0.5%; wall goals 62% -> 73%.
  - **But it lost precision near the goal:** centre goals 87% -> 80%, "other miss" (close but
    not within 0.05) rises. Likely cause: the IC threshold = the latent size of a 0.05 offset
    (median), so about half of "0.05 away" counts as arrived. Inside that ball the critic says
    0 everywhere, so the planner has no reason to get closer. The ruler is good far away and
    blind up close; Euclidean latent distance is the opposite.
  - Wall pins barely changed (8.2 -> 7.0), unlike the oracle (25 -> 1.5). Unclear why; one guess:
    in latent space, "pinned at the wall near the goal, still" may itself look arrived.
  - My prediction: "won't beat its own score, fixes both" -> score: right (77 vs 78);
    far misses fixed, pins not.

## E13. Hindsight critic on z, no threshold, no self-stop, 3 seeds (2026-11-05) `experiments/critic_hindsight.py`

- **Question:** remove the latent IC threshold from E12. Does the critic keep its far-away
  fix AND get its precision near the goal back? Goal = "there AND still" (no compromise).
- **Done:** per seed: train JEPA (as E10), freeze it. Explore 3000 random walks of 30 pushes
  with RESTS (15% chance per push to start 3 zero pushes in a row). Goal moments = moments
  right after 3 zero pushes: still by construction (friction), known from the agent's own
  pushes, so NO threshold anywhere. Goal latent = frame there twice + zero push (same format
  as a real goal). Label for moment i, goal moment j >= i of the same walk = j - i pushes
  (hindsight: the walk DID reach that still spot at j). Asymmetric critic (0.9/0.1) on
  (z_here, z_goal), as E12. NO self-stop in both rows (arrive_dist = 0): every episode uses
  the full 40-push budget. Same 200 tasks.
- **Checks:** speed at goal moments: max 0.025, mean 0.006 (< 0.05 = still: OK). ~12,700 goal
  moments per seed. Critic at the goal itself (true label 0): predicts 0.42 / 0.18 / 0.10
  pushes (seeds 0/1/2). Mean label 7.7, mean prediction 5.2 (leans low, as intended).
- **Result (3 seeds):**

  Learned agent (pixels only) in both rows, no self-stop. Only the planner's cost differs.

  | learned agent's cost                | all            | wall goal      | centre goal    | pinned | far miss | other miss (centre) | reached AND still |
  | ----------------------------------- | -------------- | -------------- | -------------- | ------ | -------- | ------------------- | ----------------- |
  | Euclidean latent, no self-stop      | 79.2 ± 1.7     | 61.9 ± 7.9     | 88.5 ± 1.7     | 6.8    | 6.2      | 10.5                | 70.5              |
  | hindsight critic on z, no self-stop | **88.5** ± 4.6 | **81.4** ± 6.5 | **92.3** ± 4.4 | 6.0    | **0.0**  | **5.9**             | **83.0**          |

  Per seed (all): Euclidean 78.5 / 77.5 / 81.5 -> critic 82.0 / 92.5 / 91.0.

- **Concluded:**
  - **Best learned agent so far: 79% -> 88.5%**, "reached AND still" 70.5 -> 83. Far misses
    gone (0.0%). Wall goals 62 -> 81. Centre goals no longer drop (88.5 -> 92.3).
  - **The threshold was E12's problem.** E12's centre "other miss" was 19%; here 5.9%. With
    hindsight labels there is no flat "0 everywhere" ball near the goal, so the cost keeps
    pulling the dot in. (E12 changed two things at once; E13 keeps the critic on z and removes
    the threshold, and the drop disappears, so the threshold is the likely culprit.)
  - **Dropping self-stop alone changed nothing** (Euclidean: 78.0 with stop (E12 row 1) vs
    79.2 without: within noise).
  - **Still open: wall pins (6.0%), and seed spread (82 vs 92.5).** Seed 0's critic says 0.42
    pushes at the goal itself vs 0.10 for seed 2, and it scored worst: a hint that how well
    the critic knows "here = 0" matters. Not proven (3 seeds).
  - The oracle's critic (E11) reached 96% with 1.5% pins: the remaining gap is the learned map.

## E14. A look at the wall pins left after E13 (2026-11-05) `experiments/pins_look.py`

- **Question:** E11 (true states + true physics) cut pins 25% -> 1.5%; E13 (learned) still has 6%.
  Is the critic fooled by pinned states, or does the planner's imagination fail at the wall?
- **Done:** same agents as E13 (3 seeds). For every pinned task (ends ON a wall, not within
  0.05), ask the critic "pushes to go" at three spots: PINNED (where it ended), NEAR (0.03 per
  axis from the goal toward the middle, still), GOAL (at the goal, still). Then let the planner
  choose one more push from the pinned spot and score the outcome with the critic twice:
  IMAGINED (predictor's z) and REAL (world steps, then encode).
- **Result:** pins: 23 / 9 / 4 of 200 (seeds 0/1/2).
  - Most pins are near misses: miss 0.05-0.08 in 23 of 36 (the goal hugs the wall).
  - Critic rates pinned WORSE than near: 91% / 56% / 50%. The "fooled" cases are goals within
    ~0.03 of the wall, where the pinned spot is about as close as NEAR (my probe was poorly
    placed for those), so the critic is mostly not fooled.
  - Critic's resolution is coarse: NEAR (0.04 away) is rated 2-5 pushes, GOAL ~0-0.7.
  - **Imagined vs real, one push from the pin:** imagined outcome looks better than the real one
    in 35 of 36 pins, by up to ~2 pushes (e.g. 3.4 imagined -> 5.7 real). Often the real outcome
    equals the pinned value: the push did nothing.
- **Concluded (tentative):**
  - The pin is mainly an IMAGINATION failure at the wall: the planner picks pushes the
    predictor says will help, but they don't move the dot (wall contact = abrupt dynamics).
    Fits E11, where the true predictor + critic left only 1.5% pins.
  - Missing control: is the imagined-vs-real gap bigger AT the wall than away from it? Without
    it, "the predictor is worse at walls" is a hypothesis, not a finding.
  - **Update after E15: this conclusion is NOT supported.** E15 finds the predictor no worse at
    walls than its own encoder. And this look has a built-in bias (the "optimizer's curse"):
    the planner picks, out of ~1500 candidates, the push whose IMAGINED outcome is best, so the
    winner is the one whose imagination error happens to flatter it most. "Imagined looks
    better than real" is expected for the chosen push ANYWHERE, not only at walls. The fair
    control: the same gap for planner-chosen pushes away from walls.

## E15. Is imagination worse at the wall? More data or more training? 5 seeds (2026-11-06) `experiments/predictor_walls.py`

- **Question:** (1) control for E14: is the predictor's error larger at walls than in open
  space? (2) does more data or more training reduce it?
- **Done:** one fixed test set (world seed 999): 40,000 true transitions s_prev -> s0 -> s1
  with random pushes. Real z1 = encode what happened; imagined z1' = predictor(encode(s0 obs),
  push). A linear probe (straight-line read-out z -> x, y) fit on real z, half the set, scored on
  the other half, gives errors in WORLD units. Split by where s0 is: open (> 0.1 from walls),
  near wall, ON wall pushing INTO it, ON wall pushing AWAY. Grid: 30k / 120k records x 3k / 12k
  training steps, 5 seeds each (20 trainings).
- **Terms:** probe(real) = how precisely position can be read from a REAL z (the floor: the
  imagination can't be judged finer than this). probe(imagined) = the same for imagined z.
  Numbers = median position error, world units (the "reached" bar is 0.05; 1 pixel = 0.032).
- **Result** (mean ± std over 5 seeds): training records touching a wall: ~14% in every setting.

  | records     | steps | open: real / imagined | near wall     | ON wall, INTO | ON wall, AWAY |
  | ----------- | ----- | --------------------- | ------------- | ------------- | ------------- |
  | 30k (today) | 3k    | 0.033 / 0.034         | 0.035 / 0.038 | 0.043 / 0.045 | 0.032 / 0.038 |
  | 30k         | 12k   | 0.048 / 0.048         | 0.048 / 0.047 | 0.062 / 0.062 | 0.043 / 0.045 |
  | 120k        | 3k    | 0.032 / 0.033         | 0.035 / 0.037 | 0.043 / 0.045 | 0.031 / 0.035 |
  | 120k        | 12k   | 0.052 / 0.053         | 0.053 / 0.053 | 0.070 / 0.072 | 0.045 / 0.049 |

- **Concluded:**
  - **Imagination adds almost nothing on top of the floor** (imagined - real <= 0.006
    everywhere). The predictor is about as good as the encoding it predicts. At this
    resolution, walls are NOT where the predictor fails. E14's conclusion is withdrawn.
  - **ON wall, pushing INTO it is the hardest place to READ position from z** (0.043 vs 0.033
    open), for real z too. So the weak spot is the MAP (encoder), not the imagination.
  - **More data: no change. More training: worse** (0.033 -> 0.048 open). Same story as E7: the
    map gets less straight-line-readable as training goes on (the fold forms late).
  - **The floor is ~1 pixel** (0.033 vs 1 pixel = 0.032), and the pins are misses of 0.05-0.08
    (E14). So the precision we ask for (0.05) is about 1.5 pixels: the image resolution may be
    the real limit. Not proven: a linear probe may read z worse than the critic does.

## E16. Image resolution: 32x32 vs 64x64, 5 seeds (2026-11-06) `experiments/resolution.py`

- **Question:** are precision misses and wall pins limited by image resolution (E15: the map
  reads position only to ~1 pixel)?
- **Done:** the E13 agent unchanged (hindsight critic on z, no self-stop, 40-push budget, same
  200 tasks) at 32x32 and 64x64. Same PHYSICAL blob size (blob_px 1 at 32, 2 at 64), so only
  the pixel count changes. 5 seeds each (32x32 re-run, not reused from E13's 3 seeds).
- **Result** (mean ± std over 5 seeds):

  | image | all            | wall goal  | centre goal    | pinned    | other miss (centre) | other miss (wall goal) | reached AND still |
  | ----- | -------------- | ---------- | -------------- | --------- | ------------------- | ---------------------- | ----------------- |
  | 32x32 | 89.5 ± 5.2     | 82.6 ± 9.1 | 93.2 ± 3.6     | 5.0 ± 4.1 | 5.4                 | 5.7                    | 83.8              |
  | 64x64 | **94.1** ± 2.5 | 85.7 ± 6.7 | **98.6** ± 1.8 | 4.5 ± 2.6 | **0.5**             | 3.1                    | **89.2**          |

  Per seed, pinned %: 32x32: 13.0 / 4.5 / 2.0 / 2.5 / 3.0; 64x64: 5.0 / 7.0 / 1.0 / 2.0 / 7.5.
  Median miss of the misses: 0.055-0.066 (32x32), 0.055-0.074 (64x64): still near misses.

- **Concluded:**
  - **Away from walls, precision WAS resolution-limited:** centre goals 93 -> 98.6%, centre near
    misses 5.4% -> 0.5%. More pixels = a more precise map = more precise arrival.
  - **Wall pins are NOT resolution-limited:** 5.0 -> 4.5% (within noise; wall-goal pins 11.7 ->
    11.1%). At 64x64, pins are most of what's left (4.5 of 5.9% failures).
  - So walls have a problem of their own, and it is not the predictor (E15) and not the pixel
    count (E16). Still unknown: what the agent DOES at the wall (look at the episodes).

## E17. A look at pinned episodes, push by push, 32x32, 5 seeds (2026-11-06) `experiments/pins_episodes.py`

- **Question:** what does the agent DO in episodes that end pinned? Three stories: (i) PRESS:
  stays and pushes into the wall; (ii) TRIES: leaves and comes back; (iii) IDLE: stays, no push.
- **Done:** E13 agent, all 200 tasks, every push and true state recorded. For each pinned
  episode, on the wall it ends on: first touch (push number), leaves (times it left again),
  into (mean push component INTO the wall while on it: +1 full into, -1 full away), along
  (mean |push| along the wall), and the final miss split into normal (out from the wall) and
  along. Control: of the REACHED wall-goal tasks, how many touched a wall on the way?
- **Result:** 48 pinned episodes: **(ii) TRIES 30, (i) PRESS 18, (iii) IDLE 0.**
  - While on the wall it pushes INTO it on average in 46 of 48 (into +0.01 to +0.62;
    the other two: 0.00 and -0.10).
  - Pushes along the wall are small (mostly 0.04-0.10), although sliding along is free here.
  - Miss geometry: when the goal is 0.05-0.15 out from the wall, the dot sits on the wall
    right "below" the goal (miss mostly normal, along ~0.01-0.03). When the goal hugs the wall
    (< 0.035 out), the dot is on the wall but 0.04-0.08 off ALONG it.
  - Control: 207 / 291 (71%) of REACHED wall-goal tasks also touched a wall on the way.
- **Concluded:**
  - **Touching the wall is normal; staying is the failure.** Most successes touch a wall too.
  - **The agent keeps pushing into the wall**, in both stories. TRIES leaves and comes back;
    PRESS never leaves. It does not slide along the wall toward the goal either.
  - It is not idle: the planner actively chooses into-the-wall pushes. WHY is still open.
    Leading guess: near the wall the map squeezes the strip between the wall and ~0.1 out
    (E15: position is hardest to read there), so the critic sees little difference between
    "on the wall" and "at the goal 0.06 out", and pressing (instantly still) looks as good.
    (Refuted by E18.)

## E18. Critic profile: does the critic see the wall-goal gap? 32x32, 5 seeds (2026-11-06) `experiments/critic_profile.py`

- **Question:** E17's guess: the map squeezes the strip between the wall and a wall goal, so
  the critic can't see the gap and "pressed and still" looks as good as the goal.
- **Done:** E13 agents. For each goal, a STILL dot walked along the line from its nearest wall
  out through the goal; u = signed distance from the goal (negative = toward the wall). At each
  spot: critic(z_spot, z_goal) in pushes, and latent distance |z_spot - z_goal|. Wall goals
  (70) vs centre goals (reference). Mirror test: for each wall goal (g out from the wall), three
  spots at the SAME true distance g from the goal: ON the wall resting (zero previous push), ON
  the wall pressing (previous push = full push into the wall), and the mirror spot g further out.
- **Result** (means over tasks and 5 seeds):

  | u (from goal)        | -0.06 | -0.04 | -0.02 | 0    | +0.02 | +0.04 | +0.06 |
  | -------------------- | ----- | ----- | ----- | ---- | ----- | ----- | ----- |
  | wall goals: critic   | 4.95  | 3.73  | 1.81  | 0.24 | 1.55  | 3.18  | 4.47  |
  | wall goals: latent   | 0.91  | 0.65  | 0.34  | 0.00 | 0.32  | 0.58  | 0.82  |
  | centre goals: critic | 4.46  | 3.09  | 1.29  | 0.08 | 1.20  | 2.96  | 4.36  |

  Mirror test (pushes to go): at goal 0.24; ON wall resting 3.54; ON wall pressing **4.75**;
  mirror (same distance, out) 3.31. Wall spot rated better than its mirror: resting 48%
  (a coin flip), pressing 20%.

- **Concluded:**
  - **Guess refuted. The critic and the map see the gap fine:** a clean V with its bottom at the
    goal, as steep on the wall side as on the open side, close to the centre-goal curve.
  - **Pressing is rated WORSE** (4.75 vs 3.54 resting): the critic does not reward the press.
  - So for STILL states the cost is honest at the wall. The failure must be in PLANNING from
    the wall: the moving states on the way out, multi-step imagination from a wall contact
    (E15 tested one step only), or the search (CEM) itself. E11 (true imagination, critic on
    true states) had 1.5% pins, so the CEM + summed-critic recipe can work.

## E19. Swap test: learned vs true imagination at the pinned states, 32x32, 5 seeds (2026-11-06) `experiments/swap_imagination.py`

- **Question:** is the multi-step (10-push) LEARNED imagination what keeps the dot pinned?
- **Done:** E13 agents; the 48 states where their episodes end pinned (as E17). Two planners,
  same CEM, same critic, only the imagination differs:
  (A) learned: the predictor imagines z, push after push;
  (B) true: the world's physics imagines the true state; each imagined step is rendered as
  (previous imagined frame, new frame) + the push, encoded by the SAME encoder, scored by the
  SAME critic (a diagnostic, not a fair agent: it uses the world's physics).
  Measured: (1) the first push each one chooses at the pinned state (into the wall or out);
  (2) rescue: 10 more real pushes planned by A or by B; reached the goal (< 0.05)?
- **Result** (all 5 seeds pooled, 48 pinned states):

  | imagination (same critic, same CEM) | first push INTO the wall | mean "into"             | rescued in 10 pushes |
  | ----------------------------------- | ------------------------ | ----------------------- | -------------------- |
  | (A) learned                         | 42 / 48                  | +0.08 to +0.33 per seed | **7 / 48** (15%)     |
  | (B) true                            | 34 / 48                  | -0.02 to +0.11 per seed | **32 / 48** (67%)    |

- **Concluded:**
  - **The learned imagination is the main culprit.** Same critic, same search: true
    imagination frees 2 in 3 pinned dots; learned imagination frees 1 in 7.
  - B's first push still often points slightly into the wall, but weakly (mean ~+0.05 vs
    ~+0.2); it leaves within the next pushes. The first push alone is not the full story.
  - "Imagination" here = two things at once: the predictor's drift over 10 steps, AND the
    critic reading PREDICTED z (it was trained only on real, encoded z). Not yet separated.
  - 16 / 48 are not rescued even by B: what's left is for the search (CEM), the critic on
    moving states, or 10 pushes being too few.
  - Links to a parked idea: "chains of pushes in training, revisit if multi-step imagination
    drifts" (IDEAS.md).

## E20. How does the 10-push imagination go wrong? Pinned vs open, 5 seeds (2026-11-06) `experiments/imagination_drift.py`

- **Question:** (my reading) the critic misreads predicted z; (the learner's reading) the
  predictor drifts into GAPS of the map where no real state encodes, the critic's score there
  is meaningless, and plans that exploit it win ("bad money drives out good"). Is it either?
- **Done:** E13 agents. PINNED = 48 states where episodes end pinned; OPEN = 500 states of the
  same episodes after 20 pushes, > 0.15 from walls. From each, 64 random 10-push plans (like
  CEM's first round: mean 0, std 0.5). Each imagined twice: learned (predictor) and real
  (physics -> render -> encoder). Per step h: drift = probe position error of the imagined z
  (world units); off-map = distance from the imagined z to the nearest of 50k real z, divided
  by the same for held-out real z (1 = looks real, >> 1 = in a gap); flattery =
  critic(imagined) - critic(real), pushes (negative = imagination looks better). Selection:
  the plan with the best IMAGINED total, ranked by REAL total among the 64 (1 = truly best).
  Pattern: correlation between pushing INTO the wall and flattery (pinned states).
- **Result** (mean over 5 seeds):

  | step h           | 1     | 2     | 4     | 6     | 8     | 10    |
  | ---------------- | ----- | ----- | ----- | ----- | ----- | ----- |
  | drift, PINNED    | 0.055 | 0.057 | 0.057 | 0.059 | 0.060 | 0.062 |
  | drift, OPEN      | 0.030 | 0.034 | 0.040 | 0.046 | 0.051 | 0.056 |
  | off-map, PINNED  | 1.07  | 1.07  | 1.05  | 1.02  | 1.04  | 1.01  |
  | off-map, OPEN    | 0.99  | 1.00  | 1.01  | 1.01  | 1.02  | 1.02  |
  | flattery, PINNED | -0.11 | -0.06 | +0.02 | +0.06 | +0.07 | +0.07 |
  | flattery, OPEN   | -0.01 | -0.03 | -0.03 | -0.05 | -0.06 | -0.07 |

  Imagined-best plan's real rank among 64: PINNED median 2 (in the real top 5: 98%); OPEN
  median 1 (94%). Pattern correlation (pressing vs flattery): -0.07 (weak).

- **Concluded:**
  - **No gaps:** imagined z stay as close to real z as real z are to each other (off-map ~1).
    The "gaps of the map" reading is refuted for these plans.
  - **For random plans, imagination ranks well:** the imagined winner is a real top-5 plan in
    98% of pinned states. Flattery is small (about 0.1 push per step).
  - Drift at the wall is larger from step 1 (0.055 vs 0.030) and barely grows: the map's
    weaker read-out at the wall (E15), not compounding.
  - **This does not explain E19** (learned rescues 7/48, true 32/48). The difference must
    appear where these random plans don't reach: CEM's LATER rounds, which narrow in on
    similar, gentle plans, where tiny imagination errors decide the ranking. One small pattern
    fits: at pinned states, imagination flatters step 1 (-0.11) and under-rates later steps
    (+0.07), i.e. it slightly favours "stay now" over "pay off later". Untested.

## E21. The plans CEM converges to: learned vs true imagination, 5 seeds (2026-11-06) `experiments/plan_compare.py`

- **Question:** E20's random plans are ranked well, yet E19 rescues 7/48 vs 32/48. At the
  END of CEM's 5 rounds, is the learned imagination misled ("bad money"), or does its CEM
  simply not find the better plan ("search")?
- **Done:** at each of the 48 pinned states, CEM with the same critic, twice: plan A found with
  the LEARNED imagination, plan B found with the TRUE imagination (E19). Full 10-push plans
  kept (new: CEM.last_plan, inspection only). Both plans scored in both worlds: imagined total
  (critic summed over the 10 steps the predictor imagines) and real total (over the 10 steps
  that really happen). Where reality prefers B: BAD MONEY if the learned imagination prefers A,
  SEARCH if it prefers B too.
- **Result:**

  | plan        | imagined total | real total | imagination flatters it by | first push into wall | total push size |
  | ----------- | -------------- | ---------- | -------------------------- | -------------------- | --------------- |
  | A (learned) | 38.5           | 48.1       | **9.6**                    | +0.23                | 3.17            |
  | B (true)    | 41.8           | 44.4       | 2.6                        | +0.07                | 2.67            |

  Reality prefers B in 37 / 48. Of those: **BAD MONEY 28**, SEARCH 9.

- **Concluded:**
  - **Bad money, at the fine level.** The learned imagination rates its own plan better than
    the truly better plan in 28 of 37 cases. The learner's Gresham reading was right; the place
    was wrong (not gaps found by random plans, but errors FOUND BY THE SEARCH).
  - **The search amplifies imagination errors about 10x:** random plans are flattered by about
    0.1 push per step (E20); the plan CEM picks is flattered by about 1 per step (9.6 over 10).
    Five rounds of "keep what looks best" select exactly the plans whose errors flatter them.
    (ML name: model exploitation.)
  - A's plans press harder into the wall (+0.23 vs +0.07) and push more overall.
  - SEARCH (9 / 37) is a minor second cause.
  - Not checked: whether A's chosen plans go off-map (E20 measured random plans only).
  - Fix directions (general, not wall-specific): (1) a better multi-step imagination (train on
    chains of pushes); (2) a planner that distrusts imagination where it is unsure (e.g. several
    predictors, penalize plans where they disagree); (3) less aggressive search.

## E22. Do the plans CEM picks go into gaps of the map? 5 seeds (2026-11-06) `experiments/plan_offmap.py`

- **Question:** E20 found no gaps for RANDOM plans. Rule 3: check where the failure happens,
  i.e. the plans CEM picks (E21's plan A, and plan B for comparison).
- **Done:** same 48 pinned states and plans as E21. Each plan imagined by the PREDICTOR; per
  step: off-map (as E20: 1 = looks like a real z) and drift = |imagined z - real z| of the
  same step (latent units; for scale, a 0.05 position offset is ~0.6-0.7 latent, E12).
- **Result** (medians over 48 states):

  | step h          | 1    | 2    | 4    | 6    | 8    | 10   |
  | --------------- | ---- | ---- | ---- | ---- | ---- | ---- |
  | off-map, plan A | 1.04 | 1.07 | 0.99 | 1.09 | 1.08 | 1.07 |
  | off-map, plan B | 0.98 | 1.05 | 1.03 | 1.00 | 0.98 | 1.02 |
  | drift, plan A   | 0.25 | 0.37 | 0.54 | 0.67 | 0.76 | 0.87 |
  | drift, plan B   | 0.25 | 0.41 | 0.50 | 0.61 | 0.71 | 0.77 |

- **Concluded:**
  - **No gaps, even for the chosen plans.** Imagined z always look like real z (off-map ~1).
    The learner's "gaps" reading is now refuted where it matters too.
  - **Drift grows steadily with the horizon** (0.25 -> 0.87, i.e. from well under to more than
    a 0.05-position-sized error), for BOTH plans, about equally.
  - So the imagination is **plausible but wrong**: each imagined z is a real-looking state,
    just not the one that will happen. Errors are about the same size for every plan; the
    search picks the plan whose errors point in a flattering direction (E21).
  - Consequence for fixes: a "does this z look real?" check would NOT catch it. Fixes must
    make the imagination more accurate over many steps (chain training) or measure its
    uncertainty (several predictors disagree).

## E23. 2-step chain training, 32x32, 5 seeds (2026-11-06) `experiments/chain_training.py`

- **Question:** does training the predictor on its own outputs (2-step chain) reduce pins?
  Decision rule set before running: drop chain training if pins don't drop beyond the spread.
- **Done:** E13 agent; only the training records change: 4 frames / 3 pushes instead of 3 / 2,
  the predictor rolls 2 steps on its own outputs, MSE averaged over both steps (equal weights),
  gradient through the chain. Same 30k records, 3000 steps, critic, planner, 200 tasks, seeds
  0-4. Baseline = E16's 32x32 row (one-step training is bit-identical in the new code).
- **Result:**

  | training       | all        | wall goal  | centre goal | pinned    | per-seed pinned %            | reached AND still |
  | -------------- | ---------- | ---------- | ----------- | --------- | ---------------------------- | ----------------- |
  | one-step (E16) | 89.5 ± 5.2 | 82.6 ± 9.1 | 93.2 ± 3.6  | 5.0 ± 4.1 | 13.0 / 4.5 / 2.0 / 2.5 / 3.0 | 83.8              |
  | 2-step chain   | 91.7 ± 2.4 | 81.4 ± 7.7 | 97.2 ± 2.0  | 4.9 ± 2.5 | 8.0 / 6.5 / 1.5 / 6.0 / 2.5  | 85.5              |

- **Concluded:**
  - **Pins did not drop (5.0 -> 4.9).** Seed by seed: down in 2, up in 2, same in 1. By the
    rule: drop the 2-STEP chain. Not "chain training" as a whole: the planner imagines 10
    steps, so a 2-step chain still trains under different conditions than use (rule 3). E23a
    tests the matching 10-step chain.
  - Side effect (not the question, so a hint only): centre goals 93 -> 97%, centre near misses
    5.4 -> 2.5%. Confounded: records hold 33% more frames.
  - Not checked: whether the 2-step chain actually reduced the 10-step drift (E22). If it
    didn't, this tested "chain training as done" rather than "a better imagination".

## E23a. 10-step chain training (matches the planner's horizon), 32x32, 5 seeds (2026-11-06) `experiments/chain10.py`

- **Question:** E23's 2-step chain didn't match the planner's 10-step imagination (rule 3).
  Does a 10-step chain make the imagination better, and does that reduce pins?
- **Done:** records of 12 frames / 11 pushes: the predictor rolls 10 steps on its own outputs,
  MSE averaged over all 10. SAME total frames as the baseline (7500 x 12 = 30000 x 3).
  Mechanism check: drift after h imagined random pushes (median |imagined z - real z|), for a
  one-step and the chain-10 predictor, also in units of that model's typical real step (maps
  are scaled differently, so only this is comparable). Pins vs E16's 32x32 row.
- **Result:**

  Drift, in units of one typical real step (mean over 5 seeds):

  | after h pushes    | 1    | 2    | 4    | 6    | 8    | 10   |
  | ----------------- | ---- | ---- | ---- | ---- | ---- | ---- |
  | one-step training | 0.07 | 0.11 | 0.15 | 0.18 | 0.20 | 0.22 |
  | 10-step chain     | 0.07 | 0.08 | 0.08 | 0.09 | 0.10 | 0.10 |

  Per seed (0-4), reached / pinned %: chain-10: 13.5 / 31.0, 89.5 / 5.0, 92.0 / 4.5,
  9.5 / 21.5, 89.0 / 8.0. One-step (E16): 79.5 / 13.0, 91.0 / 4.5, 93.5 / 2.0, 90.0 / 2.5,
  93.5 / 3.0.

- **Concluded:**
  - **The imagination got much better:** 10-step drift halved (0.22 -> 0.10 steps), and it now
    barely grows with the horizon. The chain did what it is meant to do.
  - **Pins did not drop.** In the 3 healthy seeds pins are 5.0 / 4.5 / 8.0 vs 4.5 / 2.0 / 3.0
    with one-step training. By the rule: **drop chain training as the pin fix.**
  - **2 of 5 seeds broke** (reached 13.5% and 9.5%, many far misses). Cause unknown (unstable
    training? fewer distinct records, 7.5k vs 30k? the critic?). Not looked at yet.
  - A better imagination on RANDOM plans did not remove pins. Fits model exploitation
    (Goodhart): reduce errors and the search still finds the ones that remain. The
    ensemble (E24) attacks exploitation itself. Not proven: flattery on the CHOSEN plans of the
    chain-10 agent was not measured.

## E24. Ensemble of 5 predictors, disagreement penalty, 32x32, 5 seeds (2026-11-06) `experiments/ensemble.py`

- **Question:** does penalizing plans where 5 predictors disagree stop the search from
  exploiting imagination errors, and so reduce pins? Rule: drop if pins don't drop beyond spread.
- **Done:** one-step training; 5 predictors share the encoder (one map), different random
  starting weights, trained together. Per imagined step the critic scores each member's z;
  cost = mean + beta \* std. beta = 1 fixed before running. Control: beta = 0 (average of the
  5 imaginations, no penalty). Baseline: E16's 32x32 row.
- **Result:**

  | planner                | all        | centre goal | pinned    | per-seed pinned %            | reached AND still |
  | ---------------------- | ---------- | ----------- | --------- | ---------------------------- | ----------------- |
  | single predictor (E16) | 89.5 ± 5.2 | 93.2        | 5.0 ± 4.1 | 13.0 / 4.5 / 2.0 / 2.5 / 3.0 | 83.8              |
  | ensemble, beta = 1     | 89.1 ± 2.7 | 93.1        | 4.2 ± 0.5 | 4.5 / 3.5 / 4.0 / 5.0 / 4.0  | 81.1              |
  | ensemble, beta = 0     | 90.4 ± 1.6 | 95.1        | 4.2 ± 1.1 | 2.5 / 3.5 / 5.0 / 5.5 / 4.5  | 85.2              |

  Time: ~10 min per seed (single predictor ~1.5).

- **Concluded:**
  - **Pins did not drop beyond the spread** (5.0 -> 4.2). By the rule: **drop the ensemble as
    the pin fix.**
  - **The disagreement penalty adds nothing:** beta = 1 and beta = 0 give the same pins.
  - What the ensemble does do: it removes the bad-seed outlier (seed 0: 13.0 -> 4.5) and
    shrinks the seed spread (±4.1 -> ±0.5-1.1). More stable, not better on average.
  - **A floor:** one-step, 2-step chain, 10-step chain (healthy seeds) and ensemble all leave
    ~4-5% pins (~11-13% of wall goals). Four different imagination changes, same floor.
  - **This questions E19's reading (rule 3 again).** E19 tested RESCUE from a state that was
    already pinned, not whether true imagination AVOIDS getting pinned in a full episode.
    "Imagination exploitation causes the pins" is now a weaker claim. The decisive test:
    full episodes planned with true imagination + the same critic.

## E25. Full episodes with TRUE imagination, wall goals, 5 seeds (2026-11-07) `experiments/true_imagination_episodes.py`

- **Question:** E19 tested RESCUE from an already pinned state. Does true imagination AVOID
  pins in a normal 40-push episode? (Rule 3: test where the failure arises.) After E23a/E24
  left a ~4-5% pin floor, this decides whether imagination causes the floor at all.
- **Done:** E13 agent (32x32, one-step training, hindsight critic, no self-stop). The 70
  wall-goal tasks, seeds 0-4. Two planners on the SAME tasks and seeds (paired): A = learned
  imagination (the normal agent); B = true imagination (physics imagines, rendered, same
  encoder, same critic; a diagnostic). Full episodes from the start.
- **Result** (% of the 70 wall goals):

  | planner                | reached        | pinned        | per-seed pinned %              | reached AND still |
  | ---------------------- | -------------- | ------------- | ------------------------------ | ----------------- |
  | A: learned imagination | 80.9 ± 7.1     | 11.1 ± 7.7    | 24.3 / 14.3 / 4.3 / 2.9 / 10.0 | 78.0              |
  | B: true imagination    | **94.0** ± 4.2 | **4.9** ± 3.5 | 11.4 / 4.3 / 2.9 / 1.4 / 4.3   | **90.9**          |

  Paired: B has fewer pins AND more reached in all 5 seeds. Time: A ~1 min, B ~18 min per seed.

- **Concluded:**
  - **The learned imagination causes about half the wall pins** (11.1 -> 4.9% of wall goals)
    and most of the other wall misses (reached 81 -> 94%). The paired 5/5 result is strong
    even though the spreads overlap (the seeds differ a lot; within a seed, B always wins).
  - **The other half is not the imagination:** B still pins 4.9% of wall goals, ~1.7% of all
    tasks, about the level of E11's oracle with a true-state critic (1.5%). That remainder
    belongs to the critic or the search.
  - **Why didn't chains (E23a) or the ensemble (E24) close the A-B gap?** Unknown. The 10-step
    chain halved drift on random plans, yet the gap stayed: whatever the true imagination gets
    right that matters here (contact with the wall?), those fixes did not supply.
  - E24's "floor questions E19" is resolved: imagination IS a main cause; our two fixes
    just didn't fix the part that matters.

## E26. Learn from my own episodes (on-policy data aggregation), 3 rounds, 32x32, 5 seeds (2026-11-16) `experiments/self_data.py`

- **Question:** the world model has only seen RANDOM walks; the planner drives into states they
  rarely visit (sustained pressing into walls) and exploits the errors there (E21, E25). Does
  adding the planner's OWN episodes to the training data reduce wall pins?
- **Done:** per seed, round 0 = the E13 agent (30k random records). Each round r = 1..3:
  SELF branch: the round r-1 agent plays 200 TRAINING tasks (task seed 1000 + r, never the eval
  tasks), 40 pushes each; episodes cut into records (3 frames / 2 pushes, 7,800 per round) and
  added to the pool; JEPA retrained FROM SCRATCH (same seed, 3000 steps), critic retrained on the
  new map (same exploration walks: only the world model's data changes). CONTROL branch: same pool
  sizes, extra records are random walks. Pool: 30k -> 37.8k -> 45.6k -> 53.4k (own share at r3:
  44%). Eval: the usual 200 tasks, same CEM randomness. Mechanism: FLATTERY of the plan CEM
  picked at every eval step = (critic summed over the 10 steps that would really happen, via
  TrueImagination) - (critic summed over the 10 imagined steps), / 10, pushes per step, split by
  whether the dot touches a wall. Drop rule set before running: keep only if at r3 wall-goal
  pins drop >= 3 points vs control AND are lower in >= 4 of 5 seeds.
- **Result** (wall-goal pins = % of the 70 wall goals; mean over 5 seeds):

  | branch              | all reached    | wall-goal pins | per seed (0-4)                  | flattery on wall | flattery open |
  | ------------------- | -------------- | -------------- | ------------------------------- | ---------------- | ------------- |
  | round 0 (E13 agent) | 89.9 ± 4.5     | 11.4 ± 6.3     | 22.9 / 12.9 / 5.7 / 5.7 / 10.0  | +0.92            | +0.44         |
  | self r1             | 94.9           | 6.0 ± 5.2      | 15.7 / 0.0 / 4.3 / 5.7 / 4.3    | +0.93            | +0.34         |
  | control r1          | 88.5           | 16.0 ± 5.9     | 8.6 / 18.6 / 18.6 / 24.3 / 10.0 | +1.14            | +0.37         |
  | self r2             | 94.1           | 4.0 ± 3.9      | 2.9 / 2.9 / 11.4 / 2.9 / 0.0    | +0.55            | +0.29         |
  | control r2          | 92.7           | 10.6 ± 5.8     | 2.9 / 7.1 / 12.9 / 20.0 / 10.0  | +0.96            | +0.38         |
  | **self r3**         | **95.2 ± 1.6** | **4.0 ± 2.3**  | 7.1 / 4.3 / 1.4 / 5.7 / 1.4     | **+0.55**        | +0.34         |
  | control r3          | 89.1 ± 3.6     | 9.7 ± 6.7      | 18.6 / 8.6 / 5.7 / 0.0 / 15.7   | +0.97            | +0.41         |

  Self r3: wall goals 92.9%, centre 96.5%, pinned (of all) 1.4%, reached AND still 89.6%.
  Drop rule: mean drop +5.7 points, lower in 4 of 5 seeds (seed 3: control 0.0 vs self 5.7) -> **KEEP**.

- **Concluded:**
  - **Learning from its own episodes removes the imagination's share of the wall pins.** Wall-goal
    pins 11.4 -> 4.0%, wall goals reached 83 -> 93%. That is the level of E25's TRUE imagination
    (4.9% pins, 94% wall goals): the A-B gap of E25 is closed. Best learned agent so far: 95.2%.
  - **It is the agent's OWN states, not more data:** the control with the same pool sizes stays at
    ~10-16% pins. Gain arrives at round 1 and saturates by round 2 (4.0 / 4.0).
  - **The mechanism moved as predicted:** flattery on the wall 0.92 -> 0.55 push/step (control
    stays ~1). Not a perfect per-seed predictor of pins (seed 3 control: 0 pins at +1.11).
  - **Seeds became stable:** all-reached spread ±4.5 -> ±1.6.
  - The remaining ~4% wall-goal pins = E25's floor with perfect imagination: they belong to the
    critic or the search, not the world model. The critic here was still trained on random walks
    only (the second half of "learn from your own errors").
  - Why chains (E23a) and the ensemble (E24) failed and this works: they improved the model on
    the SAME (random) states; the errors that mattered were in states only the planner visits.
    Fits method rule 3 at the level of training data: train where you are used.

## E27. The critic also learns from my own episodes, option (iii) (2026-11-16) `experiments/self_critic.py` — STOPPED after seed 0: design flaw

- **Question:** E26 left ~4% wall-goal pins, the level of perfect imagination: critic or search.
  The critic still learned from random walks only. Does adding the agent's own episodes to the
  critic's data remove the rest? (Drop rule: B >= 2 points fewer wall-goal pins than A at r3,
  in >= 4 of 5 seeds.)
- **Done:** branches from the same E13 agent: A = E26's self loop; B = same, but the critic also
  trains on all own practice episodes, each ending with 3 rest pushes (still by construction, no
  threshold); label j - i to that end moment; half of each critic batch from own episodes.
  Extra readout: reached-but-moving tasks split into LATE (first within 0.05 in the last 5
  pushes) vs WOBBLE (arrived earlier, still moving at push 40).
- **Result (seed 0):** A reproduces E26 exactly (r3: 94.0% reached, 7.1% wall-goal pins).
  **B collapses from round 1: reached 7.5 / 7.0 / 5.0%.** Stopped. Diagnosis (seed 0, round-0
  world model, so only the critic differs): 200 practice episodes; the dot first comes within
  0.05 of where it finally rests after **3.9 pushes on average**, then stays there: **90% of all
  own-episode moments are already within 0.05 of the end spot, yet carry labels of ~19 pushes**
  on average. Critic at those moments: A 1.8 pushes, B 9.1; at the end spot itself A 0.19, B 1.69.
  With the SAME world model, eval reached: A 88.5%, B 15.0%.
  Wobble readout (seed 0 only): every reached-but-moving task is WOBBLE (round 0: 4.0%, A r3:
  6.0%), none LATE.
- **Concluded:**
  - **Hindsight "j - i" measures waiting time, not distance, when the agent loiters.** A random
    walk rarely stays near one spot, so j - i is a (detoured) distance. The planner arrives in ~4
    pushes and then stays ~36 pushes near the goal, so most of its labels say "19 pushes to go"
    for states that are already there. The critic learns "at the goal = far from it" and the
    agent stops going anywhere. E9's detour problem in its worst form.
  - Not a pin result: the design is wrong, so it says nothing about whether the critic's data
    causes the last 4%.
  - A correct version needs "pushes until FIRST arrival", which needs either a judgement of
    arrival (a threshold, ideally in pushes) or the step rule with the best next push (TD /
    Q-learning: hovering at the goal then costs ~0, because the best next push from there is
    "stay"). Both are bigger changes than one experiment.
  - Hint (1 seed): the "reached but not still" gap is the planner/critic not settling (wobble),
    not the push budget.

## E28. TD critic (step rule, model-based best next push), sanity check: random walks only, 5 seeds (2026-11-17) `experiments/td_critic.py`

- **Question:** before learning from own episodes (E27 showed hindsight labels need "first
  arrival"), does a critic trained by the STEP RULE on the SAME data as E13 do at least as well?
  Pass rule set before running: mean reached no more than 2 points below E13, no seed < 80%.
- **Done:** round-0 agent (E13 world model, random data only), per seed. Same network and the same
  examples as E13 (moment i, its real next moment, a still goal moment j >= i of the same walk).
  Target = 0 if i == j, else 1 + min over candidates of V_slow(candidate, goal); candidates = the
  REAL next z + 8 imagined next z (predictor(z_i, push): the zero push + 7 random pushes). V_slow =
  copy of the critic refreshed every 400 steps; plain squared error; 20,000 steps (~2 min). Paired
  with the E13 critic on the same encoder, predictor and 200 tasks. (Learner's choices: model-based
  best next push, plain MSE, K = 8.)
- **Result:**

  | critic (same agent otherwise)     | all            | wall goal | centre goal | wall-goal pins | other miss (wall / centre) | reached AND still |
  | --------------------------------- | -------------- | --------- | ----------- | -------------- | -------------------------- | ----------------- |
  | E13 (hindsight j - i, asymmetric) | 89.9 ± 4.5     | 83.1      | 93.5        | 11.4           | 5.4 / 5.2                  | 84.9 ± 4.5        |
  | **TD (step rule)**                | **97.5 ± 1.5** | **93.4**  | **99.7**    | **4.3**        | 2.3 / 0.3                  | **95.5 ± 1.8**    |

  Per seed reached: E13 82.0 / 91.5 / 90.5 / 89.5 / 96.0; TD 97.5 / 95.0 / 99.0 / 99.0 / 97.0
  (better in 5 of 5). Critic numbers (20k walk examples): label j - i mean ~7.7, E13 ~5.2, TD
  ~4.5 pushes; correlation E13 vs TD 0.96-0.97; TD at the goal itself 0.74-0.88 (E13 0.1-0.4).
  Sanity rule: +7.6 points, lowest seed 95.0% -> **PASS**.

- **Concluded:**
  - **Best agent so far, from random data only:** 97.5% reached, 95.5% reached AND still, centre
    goals 99.7%. Better than E26's own-episode loop (95.2 / 89.6) without any own episodes.
  - **The stillness gap is mostly closed** (reached - still: 5.0 -> 2.0 points). Fits E27's hint
    that the gap was the critic not rewarding an exact stop: "stay" is always a candidate, so a
    state that can stop at the goal is valued below one that drifts past.
  - **Same landscape, shorter and sharper:** TD agrees with E13 (corr 0.97) but says ~0.7 push
    less on average (no detours: best next push instead of the walk's push).
  - **Wall-goal pins 4.3% with LEARNED imagination** = the level E25 reached only with TRUE
    imagination + the E13 critic (4.9%). So the "imagination share" of pins depends on the
    critic too: a critic with no detours in its labels leaves less for the search to exploit.
    How exactly is not measured (flattery was not recorded here).
  - Known flaw, harmless so far: no "arrived" judgement, so the value AT the goal is ~0.8, not 0
    (the moment before the goal, identical in z, has target 1). Precision did not suffer
    (centre other-miss 0.3%).
  - Next (agreed order): the E27 test, i.e. TD critic + own episodes: does it avoid the collapse?

## E29. TD critic + own episodes (E27's test with the step rule), 3 rounds, 5 seeds (2026-11-17) `experiments/td_self.py`, look: `experiments/td_self_look.py`

- **Question:** (1) does the TD critic learn from own episodes without E27's collapse (branch B)?
  (2) learner's prediction: the remaining wall pins come from the predictor not knowing planner
  states, so the world model learning from own episodes removes them (branch A vs round 0).
- **Done:** round 0 = E28 agent (TD critic, random data). Both branches: world model learns from
  own episodes as in E26. A: TD critic on walks only. B: TD critic on walks + all own practice
  episodes (40 pushes + 3 rests, end = goal moment; half of each batch). Seeds run as parallel
  processes (1 thread; round 0 reproduces E28 exactly). Rules set before: NO COLLAPSE (B >= A - 2,
  no seed < 80%), HELPS (B pins >= 2 points lower, 4 of 5 seeds). Loiter value = critic on
  own-episode moments already within 0.05 of the end spot.
- **Result:**

  | branch        | reached  | reached AND still | wall goals | wall-goal pins | per seed                    | loiter value |
  | ------------- | -------- | ----------------- | ---------- | -------------- | --------------------------- | ------------ |
  | round 0 (E28) | 97.5     | 95.5              | 93.4       | 4.3            | 4.3 / 7.1 / 1.4 / 0.0 / 8.6 | -            |
  | A r1          | 98.3     | 95.4              | 96.6       | 2.0            | 2.9 / 1.4 / 0.0 / 2.9 / 2.9 | 1.76         |
  | A r2          | 98.6     | 95.5              | 96.6       | 2.3            |                             | 1.72         |
  | **A r3**      | **99.5** | **95.9**          | **99.1**   | **0.6**        | 0.0 / 0.0 / 1.4 / 0.0 / 1.4 | 1.72         |
  | B r1          | 44.3     | 33.5              | 62.0       | 21.1           |                             | 6.40         |
  | B r3          | 31.8     | 25.0              | 54.9       | 23.4           |                             | 5.30         |

  NO COLLAPSE: FAIL (B 31.8 vs A 99.5). HELPS: NO.
  Look (seed 0, SAME world model, only the critic differs; still = previous push 0, pushed =
  previous push of size 0.3; pushes to go at distance d from the goal):

  | d                | 0           | 0.02        | 0.05        | 0.1  | 0.2  | 0.3  |
  | ---------------- | ----------- | ----------- | ----------- | ---- | ---- | ---- |
  | A still / pushed | 0.65 / 2.33 | 2.29 / 2.88 | 4.18 / 4.27 | 5.26 | 5.70 | 6.24 |
  | B still / pushed | 0.98 / 5.51 | 4.64 / 5.60 | 5.91 / 5.92 | 6.45 | 6.86 | 7.27 |

  Eval with the same world model: A 97.5%, B 34.0%.

- **Concluded:**
  - **Learner's prediction (2) confirmed:** with the TD critic, the world model learning from its
    own episodes takes wall-goal pins 4.3 -> 0.6% and reached 97.5 -> 99.5% (A r3). Best agent so
    far: 99.5% reached, 95.9% reached AND still, wall goals 99.1%.
  - **(1) B still collapses**, even with the step rule. Loitering states near the goal are taught
    ~5-6 pushes. The look shows what that does to the critic: its well around the goal becomes a
    SPIKE. Only "exactly at the goal and still" is low (0.98); 0.02 away is already 4.6, and from
    0.05 to 0.3 the value rises only 1.4 pushes (A: 2.1). Any recent push at the goal reads 5.5
    (A: 2.3). Near looks as far as far: the planner loses its slope and wanders.
  - Cause: no ARRIVAL judgement. The step rule charges 1 per push until the exact rested goal
    moment, so states that are effectively there (hovering, resting before the last rest) are
    counted as away. The learner's "the 3 rests poison the data" is part of it (at the goal: B 0.98
    vs A 0.65); the long hover before the rests multiplies it.
  - Fix: a fixed arrival judgement (IC): target = 0 when the state is close to the goal and still.

## E30. Two-Room, round 0: newborn vs fine-tuned from the point mass, 5 seeds (2026-11-18) `experiments/two_room_r0.py`

1. **Problem seen.** None yet: first run in a new world (`docs/WORLD-TWO-ROOM.md`). What we
   expect to bite:
   - random walks rarely pass the door: critic examples whose start and goal are on opposite
     sides drop 17.9 -> 5.3%; world-model records that change side drop 14.6 -> 3.1%;
   - for the first time, greedy is wrong: the dot must first move AWAY from the goal to reach
     the door.

2. **Suspected cause.** Not a diagnosis entry. It measures where the agent stands and tests one
   change.

3. **Change and test.**
   - **The one change:** how the agent starts.
     - **N (newborn):** random weights.
     - **F (fine-tuned):** encoder, predictor and TD critic start from the point-mass round-0
       agent of the same seed (cached, `round0(seed)`).
   - Everything else is identical between N and F:
     - same Two-Room data;
     - same training steps (JEPA 3000, TD 20000);
     - same tasks.
   - **Data sizes:** 100% (30,000 records + 3,000 walks, as before) and 10% (3,000 + 300).
     - Transfer shows as data saved, so the 10% size is where F can show a benefit.
     - Adding 30% would cost about 40% more run time.
   - **Also measured (no rule, looks only):**
     - **Z (zero-shot):** the point-mass agent on Two-Room with no new training. What does the
       old agent already do in a walled world it never saw?
     - **Forgetting:** F at 100% on the old open-table tasks. Compare with its point-mass
       starting point (97.5%).
     - **Failure detectors** (open question 8), per episode, using only what a real robot
       has. How well each one picks out the true failures (AUROC: 0.5 = chance, 1 = perfect):
       - (a) surprise: mean |predicted z − encoded z| after each push;
       - (b) TD shortfall during play: (1 + V(next)) − V(here), how much LESS than the
         promised 1 push of progress was made. Mean over pushes where V(here) >= 2 (outside the
         goal pit, where it is ~1 by construction even after success). Defined before running.
       - (c) own "not arrived": the critic's value at the end of the episode.
   - Rounds of play (E26/E29 loop) are NOT in E30. They come after, as the learning-from-failure
     experiment.
   - **Learner's prediction** (fill in before running):
     - N at 100%: same room 99%; other room, straight line through the door 99%; other room
       with a detour 99%.
     - F vs N at 10%: 95% vs 70%.
     - F vs N at 100%: 95% vs 95%.
     - Z (zero-shot): 61.5% (102+21 out of 200 task).
     - The best failure detector: TD error, since the biggest change is "the the sense of right or wrong & the extent to which a state is closer to a goal". The Predictor only needs to adapt for the long range barrier suprise, its local scale preformance should not drop too badly.

4. **Rule set before running** (mean over 5 seeds; "reached" as always: within 0.05 at the end
   of 40 pushes):
   - **TRANSFER HELPS:** at 10% data, F − N >= 5 points reached, AND F > N in at least 4 of 5
     seeds.
   - **TRANSFER HURTS:** at 100% data, F < N by 2 or more points.
   - **CROSS-ROOM IS THE PROBLEM:** N at 100%: the detour split is 10 or more points below same
     room. If so, the next entry diagnoses whether the critic or the predictor fails. Use a swap:
     true imagination with the learned critic, and learned imagination with the true-distance
     critic.
   - **DETECTOR USABLE:** AUROC >= 0.8 on 4 of 5 seeds (scored on N100; n/a for a seed with fewer
     than 5 failures).

5. **What will be done.**
   - **Tasks:** 200 fixed tasks from `TwoRoomWorld(seed=123)`; start and goal still and outside
     the wall. They split three ways, by path:
     - **same room:** 102 tasks;
     - **other room, straight line through the door:** 21;
     - **other room, detour needed:** 77. Mean detour 0.08 longer than the straight line, at
       most 0.46.
   - **Also split by path length** (the shortest way around the wall): 0-0.3 (37 tasks),
     0.3-0.6 (75), 0.6-0.9 (67), 0.9 or more (21). If failures pile up at long paths while short
     ones succeed, that is the hierarchy signal.
   - **Metrics:**
     - reached; reached AND still;
     - outer-wall pins;
     - inner-wall pins: ended on a face or door edge, not at the goal.
   - **Per seed:**
     - N10, N100, F10, F100: 4 trainings;
     - Z: 1 evaluation;
     - forgetting: 1 evaluation;
     - the 5 point-mass round-0 agents are made once and cached (only seed 0 exists now).
   - **Code to change first:**
     - `make_tasks`, `self_data.run` and `build` hard-code `PointMassWorld`; they need a
       world-class argument;
     - default stays `PointMassWorld`, so old experiments run unchanged. Checked: the cached
       seed-0 agent gives 97.5% on the old tasks through both `self_data.run` and the new episode
       loop, as in E28;
     - `train_td(init=...)` starts the critic from given weights (F).
   - **Time:** each training is about 3-4 min per seed at 8 threads (JEPA 30 s, TD 140 s,
     evaluation 55 s). About 20 min per seed, about 1.5 h for 5 seeds run in parallel, plus about
     20 min once for the point-mass caches.

6. **Result.** 5 seeds, about 50 min with all 5 in parallel. The point-mass agents reproduce E28
   per seed (97.5 / 95.0 / 99.0 / 99.0 / 97.0). Full output: `out/e30_summary.txt`.

   | agent         | reached  | still    | same room | door straight | detour | path <0.3 | 0.3-0.6 | 0.6-0.9 | 0.9+ | inner pins | outer pins |
   | ------------- | -------- | -------- | --------- | ------------- | ------ | --------- | ------- | ------- | ---- | ---------- | ---------- |
   | Z (zero-shot) | 3.6      | 2.2      | 5.3       | 3.8           | 1.3    | 4.9       | 5.3     | 1.8     | 1.0  | 27.3       | 32.7       |
   | N10           | 52.4     | 41.2     | 61.2      | 61.0          | 38.4   | 60.0      | 58.1    | 43.9    | 45.7 | 14.5       | 14.4       |
   | F10           | 61.4     | 53.8     | 71.6      | 76.2          | 43.9   | 77.3      | 67.7    | 49.6    | 48.6 | 16.6       | 11.7       |
   | N100          | 77.0     | 72.3     | 80.2      | 82.9          | 71.2   | 82.7      | 77.6    | 72.5    | 79.0 | 9.2        | 5.0        |
   | **F100**      | **82.9** | **80.5** | **91.0**  | **91.4**      | 69.9   | 90.8      | 90.9    | 73.4    | 70.5 | 10.6       | 6.1        |

   Per seed, reached:

   | agent | per seed                         |
   | ----- | -------------------------------- |
   | Z     | 6.0 / 5.0 / 1.0 / 1.5 / 4.5      |
   | N10   | 54.5 / 50.5 / 62.5 / 41.0 / 53.5 |
   | F10   | 68.5 / 54.0 / 61.0 / 61.0 / 62.5 |
   | N100  | 77.5 / 65.0 / 82.0 / 87.0 / 73.5 |
   | F100  | 89.5 / 81.0 / 86.5 / 77.5 / 80.0 |

   Forgetting: F100 on the old open-table tasks reaches **39.2%** (36.5 / 29.5 / 41.0 / 42.0 /
   47.0), against 97.5% before fine-tuning.

   Failure detectors, AUROC on N100, per seed (F100 in brackets):

   | detector         | per seed                                           |
   | ---------------- | -------------------------------------------------- |
   | (a) surprise     | 0.88 / 0.62 / 0.86 / 0.55 / 0.56 (F100: 0.89-0.96) |
   | (b) TD shortfall | 0.81 / 0.83 / 0.88 / 0.84 / 0.81 (0.91-0.97)       |
   | (c) final value  | 0.93 / 0.91 / 0.92 / 0.91 / 0.83 (0.96-0.98)       |

   Rules:
   - TRANSFER HELPS: **YES**. +9.0 points at 10% data; F > N in 4 of 5 seeds.
   - TRANSFER HURTS: **NO**. At 100% data, F is +5.9 points (F > N in 4 of 5 seeds).
   - CROSS-ROOM IS THE PROBLEM: **NO** (N100 same room − detour = +9.0, the rule needed 10).
   - DETECTOR USABLE: surprise NO (2 of 5 seeds); TD shortfall YES (5 of 5); final value YES
     (5 of 5).

   Learner's predictions vs result:

   | prediction                    | result                                               |
   | ----------------------------- | ---------------------------------------------------- |
   | N100: 99 / 99 / 99            | 80 / 83 / 71                                         |
   | F vs N at 10%: 95 vs 70       | 61 vs 52 (right direction)                           |
   | F vs N at 100%: 95 vs 95      | 83 vs 77                                             |
   | zero-shot 61.5                | 3.6                                                  |
   | TD error is the best detector | usable at 5 of 5; the final value is a little better |

7. **Conclusion.**
   - **Transfer helps, at both data sizes.** Starting from the point-mass weights gives +9 points
     at 10% data and +6 at 100%. The point-mass agent is useless here as it is (3.6%), yet it is a
     better STARTING point than random weights. What transfers is not "a working agent" but
     something reusable inside it.
   - **The surprise: the whole agent got worse, not just at crossing rooms.** The newborn on full
     data reaches 77% (point mass: 97.5%). It fails 20% of SAME-room tasks, where the wall is
     never in the way. Detours are only 9 points worse than same room, and long paths are not
     clearly worse than short ones (82.7 / 77.6 / 72.5 / 79.0). So, as of now: no hierarchy
     signal, and the cross-room rule failed.
   - **The agent depends on its exact background.** The point-mass agent drops 97.5 -> 3.6% when
     a constant 2-pixel stripe appears. After learning Two-Room, it drops 97.5 -> 39% on the
     plain table. Both directions say the map (encoder -> z) is tied to the exact background, not
     only to the dot. Hypothesis, not yet tested: the encoder reads the whole frame, so a changed
     background moves every z.
   - **Failure detection without the answer key works.** The critic's own final value picks out
     the failures (AUROC 0.83-0.98), and the TD shortfall during play does almost as well
     (0.81-0.97). The TD shortfall matters more for a real robot: it is available DURING the
     episode, so it can stop early or ask for practice. Surprise is unreliable on the newborn.
     All detectors get better as the agent gets better.
   - **Open, next:**
     - Why do same-room tasks fail in Two-Room? Candidates: the wall stripe changes perception
       (encoder); the critic or predictor near the wall; less coverage of the data. The test:
       swap parts as in E19, i.e. true imagination and a true-distance cost, on N100.
     - Background dependence: a linear probe of position from z, trained on open-table frames
       and tested on Two-Room frames (and the reverse).

8. **Method lesson.**
   - Measure zero-shot and forgetting even when they look like side questions. Here they gave
     the strongest signal of the run, and one nobody predicted: the agent depends on its
     background. That matters for the SO-101, where the background changes all the time.

9. **Failure analysis** (look, added 2026-11-19, `experiments/failure_analysis.py`, from the saved
   per-task records; `out/failure_analysis_e30.txt`). Each of 1000 tests (200 tasks x 5 seeds)
   gets exactly one outcome. Severity = final distance to the goal (median, in success radii of
   0.05).

   | outcome | N100 % of all | N100 % of fails | N100 median distance | F100 % of all | F100 % of fails | F100 median distance |
   |---|---|---|---|---|---|---|
   | success | 72.3 | | 0.024 | 80.5 | | 0.017 |
   | not settled (reached, still moving) | 4.7 | 17.0 | 0.027 (0.5 radii) | 2.4 | 12.3 | 0.027 |
   | inner-wall pin | 9.2 | 33.2 | **0.143 (2.9 radii)** | 10.6 | **54.4** | **0.286 (5.7)** |
   | outer-wall pin | 3.3 | 11.9 | 0.058 (1.2) | 4.5 | 23.1 | 0.060 |
   | near miss (0.05-0.3, not pinned) | 10.5 | **37.9** | 0.064 (1.3) | 2.0 | 10.3 | 0.067 |
   | far miss (> 0.3) | 0 | 0 | | 0 | 0 | |

   - **Newborn N100:** 55% of its failures are AT the goal or one radius off: near misses at a
     median 1.3 radii, plus not-settled. That is precision and settling, exactly where the
     critics' near-goal ordering is weak (E38).
     - A third are inner-wall pins: real failures (median 2.9 radii), concentrated in detour
       tasks (16.6% of detour tests).
     - No far misses at all.
   - **Fine-tuned F100:** near misses mostly gone (10.5 -> 2.0%). Inner-wall pins dominate: 54%
     of its failures, 25% of detour tests, median 5.7 radii.
   - So the two agents fail for different reasons. One misses by a hair at the goal; the other
     gets stuck on the wall on detours.
   - The best agent (E32 self r3, 92.8 / 87.2) has no per-task records; this analysis needs a
     rerun to cover it.

## E31. Background probe: is the encoder's map tied to the background? 5 seeds (2026-11-18) `experiments/background_probe.py`

1. **Problem seen** (E30):
   - The point-mass agent drops 97.5 -> 3.6% when the 2-pixel wall stripe appears.
   - After fine-tuning on Two-Room it drops 97.5 -> 39% on the plain table.
   - The newborn in Two-Room fails 20% of same-room tasks.
2. **Suspected cause** (learner): the encoder never saw the stripe and was never trained to cope
   with a changing background. So a new background moves its map, and training on the new world
   only overwrites the old map (forgetting).
   - Mechanism to check: the encoder is an MLP on raw pixels. The stripe adds a constant 0.5 on
     52 pixels, so a constant extra input enters every first-layer unit.
3. **Test.** The SAME dot states, drawn on both backgrounds:
   - only states whose whole push stays clear of the wall region, so the physics is identical;
     only the picture differs;
   - a linear probe reads (x, y, vx, vy) from z.
   - **Transfer probe:** fit on the encoder's home background, test on the other one.
   - **Refit probe:** fit and test on the other background. If refit is good but transfer is bad,
     the information is still there, but the map has MOVED.
   - Encoders per seed:
     - PM: point mass, round 0;
     - N100 and F100 from E30, retrained exactly as in E30 (JEPA only, same seed, 1 thread).
   - Position errors are in world units; reached = within 0.05.
   - **Learner's prediction:** the background explains the zero-shot collapse and the forgetting.
4. **Rules set before running** (mean over 5 seeds; position error = mean distance between the
   probe's position and the true one):
   - **BACKGROUND MOVES THE MAP:** PM encoder, open-table probe: error >= 0.05 on Two-Room frames
     (the same states), while <= 0.025 on open-table frames. The same for F100 in reverse
     (Two-Room probe, tested on open-table frames).
   - **MAP MOVED, NOT LOST:** refit error <= 0.025 where the transfer error is >= 0.05.
   - **N100's OWN MAP IS FINE:** N100's position error on Two-Room frames (its home) is within
     0.01 of PM's error on open-table frames (its home). If so, the encoder is NOT why N100
     fails same-room tasks; look at the predictor, critic and data next.
5. **What was done.** 6000 records (4000 to fit, 2000 to test) whose whole push stays clear of
   the wall region, from a fixed seed. Each record is drawn on both backgrounds. A linear probe
   with a bias, by least squares. 3 encoders x 5 seeds, about 3 min in parallel.
6. **Result.** Full output: `out/e31_summary.txt`. Position error (mean over 5 seeds, world
   units):

   | encoder               | home  | transfer  | refit | velocity R² home -> transfer | z moved by the background (typical z spread) |
   | --------------------- | ----- | --------- | ----- | ---------------------------- | -------------------------------------------- |
   | PM (home: table)      | 0.039 | **0.176** | 0.068 | 0.89 -> **-0.13**            | **7.44** (3.77)                              |
   | N100 (home: Two-Room) | 0.048 | 0.176     | 0.080 | 0.85 -> 0.57                 | 1.60 (3.79)                                  |
   | F100 (home: Two-Room) | 0.045 | 0.090     | 0.050 | 0.85 -> 0.73                 | 1.69 (3.77)                                  |

   PM transfer per seed: 0.176 / 0.285 / 0.122 / 0.196 / 0.102. No difference between near and
   far from the wall (0.148 vs 0.180): the stripe moves the WHOLE map, not just the area around
   it.

   Rules:
   - BACKGROUND MOVES THE MAP: **NO by the rule as written.** The transfer part holds
     (PM 0.176, F100 0.090, both >= 0.05). The home part fails: the home error is 0.039-0.045,
     not <= 0.025. I set 0.025 without measuring what a LINEAR probe reaches on a map that is
     not linear. The rule's threshold was wrong, not the effect; the rule stands as written.
   - MAP MOVED, NOT LOST: n/a (it depends on the rule above). For the record, refit PM 0.068 is
     worse than home 0.039, so the information is partly lost, not only moved.
   - N100's OWN MAP IS FINE: **YES.** 0.048 vs PM 0.039, within 0.01.

7. **Conclusion.**
   - The rule failed on a threshold I calibrated badly. The effect itself is large:
     - For the point-mass encoder, the stripe moves z by 7.4. That is twice the typical
       distance of a z from the centre of the whole map (3.8): the Two-Room frames land OFF the
       map.
     - Its position readout gets 4.5x worse (0.039 -> 0.176; the success radius is 0.05).
     - Velocity is gone (R² 0.89 -> -0.13).
     - With no position and no velocity, the zero-shot collapse to 3.6% is no surprise. This
       supports the learner's reasoning for the zero-shot case.
   - **Forgetting, partly explained.** The fine-tuned encoder on the plain table: position error
     doubles (0.045 -> 0.090) and z moves less (1.7). Its map moved, but less than PM's. The task
     drop (97.5 -> 39%) probably also comes from the predictor and critic, both trained only on
     Two-Room. This probe can't split those.
   - **The newborn's own encoder is fine in Two-Room, in free space** (0.048, velocity R² 0.85).
     Correction (learner, 2026-11-18): the probe excluded every record that touches the wall
     region. So it says nothing about the states where pins happen (pressed against or sliding
     along the inner wall). There, the encoder may be as under-trained as the predictor: they are
     trained jointly on the same records. That fits the learner's next step: play-retrain (E26/E29-A loop) on Two-Room.
   - Fine-tuning gives a more background-tolerant encoder (transfer 0.090 vs 0.176 for both
     single-world encoders). Seeing two backgrounds, one after the other, already helps a little.
8. **Method lesson.**
   - Calibrate a threshold on the known-good case before writing the rule. Here: measure the
     home error of a linear probe, then set the bar. A rule with an uncalibrated threshold can
     fail while the effect is 4x the margin. Keep the verdict as written, report the effect
     next to it, and fix the habit, not the past rule.

## E32. Two-Room: learn from my own episodes (E26 loop), 3 rounds, world model only, 5 seeds (2026-11-18) `experiments/two_room_self.py`

1. **Problem seen** (E30, E31):
   - The newborn on full data reaches 77.0% in Two-Room. The same recipe reached 97.5% on the
     open table.
   - It fails 20% of SAME-room tasks; inner-wall pins 9.2%, outer 5.0%.
   - Its encoder is fine on FREE-SPACE states (E31: position 0.048, velocity R² 0.85). But E31
     only used records whose whole push stays clear of the wall region, so states pressed
     against or sliding along the inner wall were NOT tested (learner's correction, 2026-11-18).
2. **Suspected cause** (learner): data coverage. Random records rarely contain what the planner
   actually does: pressing into the inner wall, sliding along it, passing the door (3.1% of
   records change side). Encoder and predictor are trained JOINTLY, so both have missed these
   states, and both can be wrong there. Play-retrain retrains both.
   - Precedent: on the open table, adding own episodes cut wall pins 11 -> 4% (E26), and with the
     TD critic took reached 97.5 -> 99.5% (E29 A).
3. **Change and test.** Start from the E30 newborn (N100, round 0). Each round r = 1..3:
   - **SELF:** the round r-1 agent plays 200 TRAINING tasks in Two-Room (task seed 1000 + r,
     never the eval tasks), 40 pushes each.
     - The episodes are cut into records (7,800 per round) and added to the pool.
     - JEPA is retrained from scratch (same seed, 3000 steps).
     - The TD critic is retrained on the new map, on the SAME random walks. Only the world model's
       data changes, as in E29 A.
   - **CONTROL:** the same pool sizes, but the extra records are RANDOM Two-Room records. This
     separates "my own data" from "just more data".
   - Pool: 30k -> 37.8k -> 45.6k -> 53.4k records.
   - **Looks (no rule), per round:**
     - the E30 splits and path-length bins; inner and outer pins;
     - failure detectors (TD shortfall, final value);
     - coverage: % of the round's new records that change side.
   - Not in E32: the critic learning from own episodes. It needs the arrival-judgement fix to
     the dataset (BOARD open question 7); deferred by the learner.
   - **Learner's prediction** (fill in before running):
     - SELF r3 reached: 90% (round 0: 77.0).
     - CONTROL r3 reached: 77.0%.
     - Same room at SELF r3: 95% (round 0: 80.2); detour at SELF r3: 85% (71.2).
     - Inner-wall pins at SELF r3: 4.6% (9.2).
4. **Rules set before running** (mean over 5 seeds). Calibration (method rule 10): on the open
   table, CONTROL moved reached by -1.4 to +2.8 points from round 0 (E26). So a gap of 5 is
   above what extra random data alone did there.
   - **OWN DATA HELPS:** SELF r3 − CONTROL r3 >= +5 points reached, AND SELF > CONTROL in at least
     4 of 5 seeds.
   - **CLOSES THE GAP:** SELF r3 reaches >= 90% (halfway or more from 77 toward the open table's
     ~99.5). If OWN DATA HELPS but this fails, the rest is likely the critic (walks only).
   - **SAME ROOM FIXED:** SELF r3 same room >= 90% (round 0: 80.2).
5. **What will be done.**
   - Round 0 must reproduce E30 N100 per seed: 77.5 / 65.0 / 82.0 / 87.0 / 73.5.
   - Practice and eval use the Two-Room world everywhere (the world argument added in E30).
   - Eval: the E30 Two-Room tasks and the E30 episode loop (same CEM randomness).
   - **Time:** per seed, round 0 + 2 branches x 3 rounds = 7 trainings (JEPA + TD) and 7
     evaluations, plus 6 practice runs. About 1.5-2 h for 5 seeds in parallel.

6. **Result.** 5 seeds, about 71 min in parallel. Round 0 reproduces E30 N100 per seed exactly.
   Full output: `out/e32_summary.txt`.

   | round       | reached  | still    | same room | door straight | detour   | inner pins | outer pins | new records changing side |
   | ----------- | -------- | -------- | --------- | ------------- | -------- | ---------- | ---------- | ------------------------- |
   | round 0     | 77.0     | 72.3     | 80.2      | 82.9          | 71.2     | 9.2        | 5.0        | (random 3.1)              |
   | self r1     | 87.5     | 81.6     | 89.6      | 92.4          | 83.4     | 6.7        | 2.0        | 2.6                       |
   | control r1  | 82.6     | 77.0     | 86.9      | 91.4          | 74.5     | 8.9        | 3.6        | 3.2                       |
   | self r2     | 85.3     | 79.6     | 89.2      | 90.5          | 78.7     | 6.1        | 3.6        | 2.2                       |
   | control r2  | 73.1     | 65.1     | 79.4      | 82.9          | 62.1     | 10.9       | 6.4        | 3.2                       |
   | **self r3** | **92.8** | **87.2** | **93.7**  | **96.2**      | **90.6** | **3.1**    | **1.3**    | 3.0                       |
   | control r3  | 79.3     | 73.7     | 83.7      | 82.9          | 72.5     | 7.5        | 5.0        | 3.3                       |

   Per seed, reached:

   | round      | per seed                         |
   | ---------- | -------------------------------- |
   | self r3    | 94.5 / 94.5 / 93.0 / 94.5 / 87.5 |
   | control r3 | 82.5 / 85.5 / 86.5 / 73.0 / 69.0 |

   Path length at self r3: 94.6 / 93.9 / 90.7 / 92.4 (flat). Detector AUROC is unchanged across
   rounds: TD shortfall 0.82-0.86, final value 0.88-0.93.

   Rules:
   - OWN DATA HELPS: **YES.** +13.5 points; SELF > CONTROL in 5 of 5 seeds.
   - CLOSES THE GAP: **YES** (92.8%).
   - SAME ROOM FIXED: **YES** (93.7%).

   Learner's predictions vs result:

   | prediction     | result |
   | -------------- | ------ |
   | SELF 90        | 92.8   |
   | CONTROL 77     | 79.3   |
   | same room 95   | 93.7   |
   | detour 85      | 90.6   |
   | inner pins 4.6 | 3.1    |

   All close; detour and pins came out better than predicted.

7. **Conclusion.**
   - **Learning from my own episodes works in Two-Room too, and more strongly than on the open
     table.**
     - 77.0 -> 92.8% reached; same room 80 -> 94%; detour 71 -> 91%; inner pins 9.2 -> 3.1%.
     - More RANDOM data does not do this (control r3: 79.3%).
     - The learner's coverage reasoning is confirmed. Encoder and predictor are retrained jointly,
       so this result can't split the gain between them.
   - **But it is NOT more door crossings.** Own records change side 2.2-3.0% of the time, no more
     than random (3.1%), yet detours went 71 -> 91%. What the own data adds is the states the
     PLANNER produces: pressing into and sliding along the inner wall, braking near goals, the
     approach to the door. Coverage of the planner's own states matters, not coverage of
     "rare events" in general. E26 found the same on the open table (pins).
   - **Retraining is noisy in Two-Room.** CONTROL moved -9 to +5 points from round 0 across
     rounds, and SELF dipped at r2 (85.3). This is far more than on the open table (E26: -1.4 to
     +2.8), so my calibration for rule 1 was too tight in the other direction. The rule still
     passed with a wide margin (+13.5, 5 of 5 seeds).
   - **Still open:**
     - 92.8% vs 99.5% for the same loop on the open table (E29 A r3);
     - the critic still learns from random walks only (open question 7);
     - no hierarchy signal: success is flat over path length (94.6 / 93.9 / 90.7 / 92.4).
     - Next candidates:
       - (a) the critic learning from own episodes, with an arrival judgement in its data;
       - (b) a probe on wall-contact states, before vs after the rounds. It can show whether the
         encoder got better there, so part of the gain is likely the encoder's. It can't measure
         HOW MUCH (learner's correction);
       - (c) the maze, where flat planning should start to fail.
8. **Method lesson.**
   - Calibrate a "noise" threshold in the SAME world. Seed-to-seed and run-to-run spread can grow
     a lot when the world gets harder. E26's spread on the open table understated Two-Room's by
     about 4x.

## E33. Is the "goal = after 3 zero pushes" recipe biasing the agent? Diagnosis, 5 seeds (2026-11-18) `experiments/rest_bias.py`

1. **Problem seen.**
   - "Reached AND still" lags "reached": open table 99.5 vs 95.9 (E29 A r3); Two-Room 92.8 vs 87.2
     (E32 self r3).
   - The critic collapses when it learns from own episodes (E27, E29 B).
2. **Suspected cause** (learner, 2026-11-18). The ONLY way a goal enters the critic's data is a
   moment right after 3 hard zero pushes. That is a biased picture of "arriving". Stillness
   always comes from doing nothing and letting friction work, never from actively braking. Two
   possible consequences, to be tested separately:
   - **(i) Behaviour:** the agent stops by coasting (pushes near zero) instead of braking (pushing
     against its velocity). Coasting from speed 0.3 drifts about 0.15 before it is still. That is
     3x the success radius, so the approach must already be slow.
   - **(ii) Values:** the critic overcharges MOVING states near the goal. In its data, the only
     road to "still" is 3 rests, so it may never have learned that one braking push can do the
     same job.
   - Learner's design constraint: the fix must not need a hand-set threshold inside the agent
     (no "within 0.05 counts as arrived"). The world model works on abstract states; a real
     robot's states have no known units. Thresholds used only to MEASURE (by us, with the answer
     key) are fine.
3. **Test** (diagnosis only; no training: the 5 cached point-mass round-0 agents, open table, the
   200 eval tasks). About 10 min.
   - **(a) Behaviour near the goal.** For every push made while within 0.15 of the goal and moving
     (speed > 0.05), classify it:
     - BRAKE: the push's component against the velocity >= 0.3;
     - COAST: push size < 0.2;
     - OTHER: everything else.
       Compare with the ORACLE (the same CEM, true physics, true state cost) on the same tasks.
       The oracle shows what the physics rewards.
     - Two conditions (added at the learner's request before running: is braking tested where it
       is actually needed, not in a slow, made-up setting?):
       - **standard:** the 200 eval tasks, starting still. This is where the "still" failures
         were observed.
       - **moving:** 200 run-up tasks. The dot starts still 0.40-0.50 from a goal in
         [0.3, 0.7]^2, then gets 2 full pushes straight at the goal (the run-up is not the
         agent's). The agent takes over about 0.08 from the goal moving at about 0.5, near top
         speed, with the run-up push as its remembered last push. Arriving fast, as a real body
         often does.
     - The BEHAVIOUR BIAS rule is applied to each condition separately.
   - **(b) Values vs truth.** States at the goal moving at speed s = 0, 0.1, 0.2, 0.3 (64
     states each, random directions; each made by a real random push, so the encoder's input is
     consistent). TRUE fewest pushes to "within 0.05 and speed < 0.05", by brute force over a
     7x7 grid of pushes up to 3 pushes (the grid makes the truth an upper bound), vs the critic's
     value. The critic carries a known
     constant offset (+2-3 pushes everywhere, MILESTONE-1 2.4), so compare the GAP (critic −
     truth) at speed s with the gap at speed 0.
   - **Learner's prediction** (fill in before running):
     - BRAKE share near the goal: learned 10% vs oracle 90%.
     - COAST share: learned 90% vs oracle 10%.
     - Extra critic gap for speed 0.3 vs speed 0: 3 vs 1 pushes.
4. **Rules set before running** (mean over 5 seeds):
   - **BEHAVIOUR BIAS:** the learned agent's COAST share >= 2x the oracle's AND its BRAKE share
     <= half the oracle's.
   - **VALUE BIAS:** gap at speed 0.3 >= gap at speed 0 + 1 push (moving states overcharged by at
     least 1 push beyond the constant offset).
   - If neither: the rest recipe isn't what holds back "still". Look at the planner's horizon and
     the success definition before changing the data.
5. **Fix candidates, if a bias is found** (no thresholds inside the agent; to decide after the
   diagnosis):
   - (A) Goals from ANY future moment of a walk, moving or not. The goal input is 2 frames + push,
     so it already says how fast the goal moment moves. "Still" stops being a special event made
     by pauses and becomes one kind of goal among many. Open question: still goals become rare,
     since random walks are almost never still.
   - (B) A critic that needs no exact-zero target at all: learn "how likely am I to be at g soon"
     from future moments of the same walk, contrastively (contrastive RL, Eysenbach et al. 2022).
     No threshold, no rest. The value comes from how often the future visits g.
   - (C) Keep the rests but vary them (1-3 zero pushes, or braking pushes), so stillness is reached
     in more ways. The cheapest, but it is still a hand-made recipe.

6. **Result.** About 10 min, 6 processes in parallel. Check: on the standard tasks the learned
   agents reproduce E28 per seed (97.5 / 95.0 / 99.0 / 99.0 / 97.0). Full output:
   `out/e33_summary.txt`.

   (a) Pushes made within 0.15 of the goal while moving (% of those pushes; mean over 5 seeds):

   | condition | who     | BRAKE    | COAST | OTHER | approach speed | reached | still    |
   | --------- | ------- | -------- | ----- | ----- | -------------- | ------- | -------- |
   | standard  | learned | 0.6      | 79.0  | 20.5  | 0.215          | 97.5    | 95.5     |
   | standard  | oracle  | 0.0      | 82.7  | 17.3  | 0.129          | 75.0    | 72.5     |
   | moving    | learned | **18.6** | 61.8  | 19.7  | 0.484          | 99.5    | **97.2** |
   | moving    | oracle  | 14.6     | 77.9  | 7.5   | 0.478          | 100.0   | 95.0     |

   Learned BRAKE / COAST per seed on moving tasks: 19 / 63 | 20 / 62 | 16 / 64 | 18 / 61 | 20 / 59.

   (b) Dots AT the goal, moving at speed s (64 states per speed):

   | speed | truth (fewest pushes) | critic | gap      | gap per seed                     |
   | ----- | --------------------- | ------ | -------- | -------------------------------- |
   | 0     | 0.00                  | 2.23   | 2.23     | 2.48 / 2.21 / 2.16 / 2.32 / 2.00 |
   | 0.1   | 1.00                  | 3.12   | 2.12     |                                  |
   | 0.2   | 1.77                  | 4.26   | 2.49     |                                  |
   | 0.3   | 1.39                  | 4.72   | **3.33** | 3.54 / 3.30 / 3.37 / 3.21 / 3.23 |

   Rules:
   - BEHAVIOUR BIAS: **NO** in both conditions. The learned agent coasts LESS than the oracle and,
     when arriving fast, brakes a little MORE (18.6 vs 14.6%).
   - VALUE BIAS: **YES, barely.** gap(0.3) − gap(0) = +1.10 pushes (bar +1). Per seed +1.06 /
     +1.09 / +1.21 / +0.89 / +1.23.

   Learner's predictions vs result:

   | prediction              | result                                       |
   | ----------------------- | -------------------------------------------- |
   | BRAKE 10% vs 90%        | 0.6 vs 0.0 (standard), 18.6 vs 14.6 (moving) |
   | COAST 90% vs 10%        | 79 vs 83, 62 vs 78                           |
   | extra gap 3 vs 1 pushes | +1.1                                         |

7. **Conclusion.**
   - **The behaviour part of the hypothesis is refuted, in THIS world.** Even the oracle, which
     knows the true physics, coasts on 78-83% of its near-goal pushes. Our friction is strong:
     0.8 per tick is 0.33 per push, so friction alone removes 2/3 of the speed every push.
     Letting friction work is close to optimal here. The learned agent's braking matches the
     oracle's, and when it arrives at top speed it ends still MORE often (97.2 vs 95.0%).
     - The rest recipe can't show a behaviour cost in a world where resting is nearly the best
       way to stop. It would show in a world where coasting is costly (low friction, or a heavy
       arm).
   - **The value part is confirmed, and small.** For a dot at the goal moving at 0.3, the critic
     charges about 1 push MORE than its usual offset (truth about 1.4 pushes; critic 4.7, against
     2.2 at rest). That fits the learner's picture: in the critic's data, the only road to "still"
     is 3 rests, never one braking push. At 0.1 there is no extra charge. Here the planner
     compensates (predictor + 10-push search), so the behaviour doesn't suffer.
   - **The remaining "still" gap is not about braking.** Arriving fast, the agent ends still
     97.2% of the time. The standard tasks' 2-point gap (97.5 vs 95.5) has another cause, not yet
     looked at.
   - Side note: the true-state oracle reaches only 75% on the standard tasks (its plain
     state-distance cost is short-sighted, known since E4). It is a fair reference on the moving
     tasks (100%), not on the standard ones.
   - **What this means for the fix.** No behaviour failure here asks for a fix of the rest recipe
     on its own. The KNOWN failure of the recipe is still E29 B: the critic can't learn from own
     episodes, because "0" exists only at the exact rested end moment. A fix of type (A) or (B)
     (goals from any future moment; contrastive critic) would address that failure AND this value
     bias together, without thresholds. A low-friction variant of the world would be the place
     to see whether the bias costs behaviour.
8. **Method lesson.**
   - Before calling a behaviour "biased", measure what the physics itself rewards (the oracle on
     the same tasks). Here 80% coasting looked like a symptom, but the oracle does the same.
   - Adding a stress condition (the moving tasks) was the right call. It is where braking
     matters, and there the learned agent beat the oracle.

## E34. Critic recipe A: goals from ANY moment (encoded as seen) vs the rest recipe, Two-Room round 0, 5 seeds (2026-11-19) `experiments/any_goals.py`

1. **Problem seen.**
   - The rest recipe's measured failure: the critic can't learn from own episodes (E27, E29 B:
     collapse to about 32%).
   - Its measured bias: fast states near the goal are overcharged by about 1.1 pushes (E33 b).
   - Both come from the same design: "goal" enters the data ONLY as the moment after 3 zero
     pushes, encoded as still.
2. **Suspected cause** (learner): the hand-made way the goal is put into the data, not the TD
   rule.
3. **Change (recipe A, learner's choice; no threshold anywhere):**
   - EVERY moment j of a walk is a goal moment for every earlier moment i <= j.
   - The goal is encoded AS IT WAS SEEN: its own z (two frames + the push between them). A moving
     moment is a moving goal; a moment after zero pushes simply looks still.
   - A task's goal (goal frame twice, zero push) is one such still moment, nothing special.
   - The TD rule is unchanged: target 0 if i = j, else 1 + min over {real next, stay, 7
     imagined pushes} of V_slow(candidate, goal).
   - The walks are unchanged (they still contain rests, as an idle robot would). Only WHICH
     moments are goals, and how a goal is encoded, change.
   - `jepa/cost.py`: `train_td(..., goals="any")`; default "rest" keeps every old experiment
     unchanged.
   - **What A does NOT change** (said before running): "0" still exists only at the exact moment
     i = j. Whether that hurts once own episodes are added is E35's question. E34 only checks that
     A does no harm and removes the E33 bias.
   - **Design:**
     - Two-Room, round 0: the E30 N100 world model (retrained exactly, as in E32 round 0) and
       the same 3,000 walks.
     - Critics R (rest recipe) and A (any moment): same TD rule, steps and seed. Paired, as in
       E28.
     - Eval: the 200 Two-Room tasks.
     - Values: E33 (b) in Two-Room physics, with dots at a goal in a room's interior (0.2 or more
       from the wall).
     - About 20-25 min.
   - **Learner's prediction** (fill in before running):
     - A reached 77% vs R 77% (R should reproduce E30 N100: 77.0).
     - A "reached AND still" 50% vs R 60%.
     - A's extra gap at speed 0.3: 0 pushes (R: about +1).
4. **Rules set before running** (mean over 5 seeds):
   - **NO HARM:** A reached >= R reached − 2 points. Calibration note: critic-only retraining
     noise in Two-Room is not measured; E32 showed retraining the WORLD MODEL moves results by
     up to 9 points. A failure here by only a few points therefore needs a second look, not a
     verdict.
   - **VALUE BIAS GONE:** A's gap(0.3) − gap(0) < 0.5 push.
   - Learner's question before running: the walks still contain rests (15% chance, 3 zero
     pushes), so near-identical resting moments get different targets (0 at i = j, about 1 at
     i = j − 1). Kept for E34 (one change; still goals need still moments in the data). The same
     clash exists in the rest recipe and is the known offset at the goal. Look: gap(0), the
     critic at a still goal, A vs R. If A's is clearly worse, varying or removing the rests is
     the next single change.
   - Next, whatever the result: E35 = recipe A + own episodes in the E32 loop (E29 B's test).

5. **What was done.** As designed in 3: 5 seeds + the brute-force truth as 6 parallel processes,
   about 20 min.
6. **Result.** R reproduces E30 N100 exactly (77.0 reached, 72.3 still, per seed 77.5 / 65.0 /
   82.0 / 87.0 / 73.5). Full output: `out/e34_summary.txt`.

   | critic          | reached | reached AND still | same room | door straight | detour | inner pins |
   | --------------- | ------- | ----------------- | --------- | ------------- | ------ | ---------- |
   | R (rest recipe) | 77.0    | **72.3**          | 80.2      | 82.9          | 71.2   | 9.2        |
   | A (any moment)  | 78.0    | **65.5**          | 83.7      | 81.0          | 69.6   | 8.5        |

   Per seed:

   | critic | reached                          | still                            |
   | ------ | -------------------------------- | -------------------------------- |
   | A      | 81.0 / 71.5 / 79.0 / 85.0 / 73.5 | 71.0 / 55.0 / 66.0 / 75.0 / 60.5 |
   | R      | 77.5 / 65.0 / 82.0 / 87.0 / 73.5 | 75.0 / 63.5 / 75.0 / 82.5 / 65.5 |

   Still is lower with A in 5 of 5 seeds.

   Values (dots at a goal in a room's interior, moving at speed s; Two-Room physics):

   | speed | truth | R    | R gap | A    | A gap |
   | ----- | ----- | ---- | ----- | ---- | ----- |
   | 0     | 0.00  | 2.40 | 2.40  | 1.98 | 1.98  |
   | 0.1   | 1.00  | 3.08 | 2.08  | 2.18 | 1.18  |
   | 0.2   | 1.83  | 4.01 | 2.18  | 2.48 | 0.65  |
   | 0.3   | 1.45  | 4.60 | 3.15  | 2.86 | 1.41  |

   Extra gap at 0.3: R +0.75, A **−0.57**.

   Rules:
   - NO HARM: **YES** (+1.0 points).
   - VALUE BIAS GONE: **YES as written** (−0.57 < 0.5). But see the conclusion: the rule was
     one-sided, and A overshot into the OPPOSITE bias.

   Learner's predictions vs result:

   | prediction               | result                              |
   | ------------------------ | ----------------------------------- |
   | reached 77 vs 77         | 78.0 vs 77.0                        |
   | still 50 vs 60 (A lower) | 65.5 vs 72.3: A lower, as predicted |
   | extra gap 0              | −0.57                               |

7. **Conclusion.**
   - **A removes the overcharge, and overshoots into an UNDERcharge.**
     - The truth says a dot at the goal moving at 0.3 is about 1.45 pushes from "there and still".
     - A charges only +0.88 over a still dot (2.86 vs 1.98). R charged +2.20.
     - A's critic treats "at the goal but moving" as almost arrived.
     - The behaviour shows it: reached is unchanged (78 vs 77), but reached AND still drops 6.8
       points, in all 5 seeds. The agent gets there but doesn't settle.
     - The learner predicted the drop in "still"; the size was smaller than predicted.
   - **The VALUE BIAS rule passed only because it was one-sided** (< 0.5). I set it expecting only
     the old bias, so it couldn't catch the opposite one. The verdict stands as written; the
     effect is reported next to it.
   - **The learner's rest-clash concern did not show as a worse offset.** The critic at a still
     goal is LOWER with A (1.98 vs 2.40), so the 0-vs-1 clash during rests is no worse under A.
   - **Why A undercharges is not known yet.** Candidates:
     - most of A's goals are MOVING moments (rest ends are about 14% of moments), so velocity
       mismatch matters less to most of its training;
     - the same 128-unit critic now covers far more kinds of goals.
     - Not tested.
   - **Next:**
     - E35 = A + own episodes, as planned. Own episodes are exactly the missing data: many slow,
       near-goal, settling moments with their own goals. If A can learn from them, the "still"
       gap may close. E35's rules should include reached AND still, not only reached.
     - If E35 doesn't recover "still", look at the undercharge directly.
8. **Method lesson.**
   - A bias rule should be two-sided when a fix can overshoot: "|extra gap| < 0.5", not
     "extra gap < 0.5".
   - And always score the behaviour the bias is about. Here "reached AND still" exposed what the
     one-sided value rule missed.

## E35. Recipe A + own episodes (E29 B's test, with any-moment goals), Two-Room, 3 rounds, 5 seeds (2026-11-19) `experiments/any_goals_self.py`

1. **Problem seen.**
   - With the rest recipe, the critic collapses when it also learns from own episodes (E29 B:
     99.5 -> 31.8% on the open table). "0" existed only at the exact rested end moment of each
     episode.
   - Recipe A (E34) makes every moment a goal and does no harm on reached, but it undercharges
     moving-at-goal states. "Still" drops 72.3 -> 65.5.
2. **Suspected cause** (learner): A lacks data of the agent settling at goals. Own episodes are
   full of it: slow, near-goal moments, each one now a goal of its own.
3. **Change:** the critic learns from walks + all own practice episodes so far (half of each
   batch, as E29 B), with recipe A.
   - **Design:** the E32 loop in Two-Room. Round 0 = E34's A agent (E30 N100 world model + A
     critic on walks). Each round r = 1..3, the agent plays 200 training tasks (seed 1000 + r),
     and the world model learns from its own episodes in BOTH branches (settled in E32).
     - **A-walks:** A critic on the walks only (as E32 self, but recipe A).
     - **A-own:** A critic on walks + own episodes (40 planned pushes + 3 rests, as E29).
     - The only difference between the branches: own episodes in the critic's data.
   - **Reference, not rerun:** E32 self r3 (rest recipe, walks only): 92.8 reached, 87.2 still.
     It is deterministic per seed, so it is a fair comparison.
   - **Looks (no rule):**
     - the E30 splits;
     - loiter value (E29): the critic on own-episode moments already within 0.05 of where the
       episode ends;
     - failure detectors.
   - **Learner's prediction** (fill in before running):
     - A-own r3: reached 95%, still 90%.
     - A-walks r3: reached 92%, still 85%.
     - A-own's extra gap at speed 0.3: 0 (A at round 0: −0.57).
4. **Rules set before running** (mean over 5 seeds, round 3). Calibration (rule 10, in THIS
   world): retraining moves Two-Room results by up to about 9 points between rounds (E32
   control). The collapse being guarded against was about 65 points (E29 B).
   - **NO COLLAPSE:** A-own reached >= A-walks reached − 5, AND no A-own seed below 70%.
   - **OWN EPISODES HELP STILL:** A-own still >= A-walks still + 5 points, AND higher in at least
     4 of 5 seeds.
   - **VALUES HONEST** (two-sided, E34 lesson): A-own |gap(0.3) − gap(0)| < 0.5 push, measured as
     in E34.
   - Reported, no rule: A-own vs the E32 reference (87.2 still).
5. **What will be done.** Round 0 must reproduce E34's A per seed (81.0 / 71.5 / 79.0 / 85.0 /
   73.5). Round 0 + 2 branches x 3 rounds. About 70-80 min in parallel.

6. **Result.** About 75 min in parallel. Round 0 reproduces E34's A per seed exactly. Full
   output: `out/e35_summary.txt`. ("gap(0)" = critic − truth for a still dot at the goal; "extra
   .3" = the extra gap at speed 0.3; "loiter" = critic on own moments already within 0.05 of the
   end spot.)

   | round                                | reached  | still | same room | detour | outer pins | gap(0)   | extra .3 | loiter   |
   | ------------------------------------ | -------- | ----- | --------- | ------ | ---------- | -------- | -------- | -------- |
   | round 0 (A)                          | 78.0     | 65.5  | 83.7      | 69.6   | 4.2        | 1.98     | −0.57    |          |
   | A-walks r1                           | 84.1     | 70.4  | 84.9      | 81.3   | 2.3        | 1.93     | −0.55    | 2.08     |
   | A-own r1                             | **26.6** | 12.1  | 27.5      | 24.7   | 22.4       | **4.54** | −0.51    | **4.95** |
   | A-walks r3                           | 85.7     | 70.6  | 84.9      | 86.0   | 4.0        | 1.89     | −0.52    | 2.01     |
   | A-own r3                             | **30.7** | 18.7  | 33.7      | 26.5   | 21.4       | **4.36** | −0.20    | **4.81** |
   | E32 self r3 (rest recipe, reference) | 92.8     | 87.2  | 93.7      | 90.6   | 1.3        |          |          |          |

   Per seed, round 3:

   | branch  | reached                          | still                            |
   | ------- | -------------------------------- | -------------------------------- |
   | A-own   | 29.0 / 35.0 / 30.5 / 34.0 / 25.0 | 17.0 / 19.5 / 19.0 / 23.0 / 15.0 |
   | A-walks | 89.5 / 80.5 / 82.5 / 90.0 / 86.0 | 78.5 / 64.5 / 65.0 / 72.5 / 72.5 |

   Rules:
   - NO COLLAPSE: **NO** (30.7 vs 85.7; the lowest seed is 25.0).
   - HELP STILL: **NO** (−51.9).
   - VALUES HONEST: YES as written (−0.20). It is meaningless here: the WHOLE curve moved up,
     and even a still dot exactly at the goal reads 4.4 pushes.

   Learner's predictions vs result:

   | prediction      | result      |
   | --------------- | ----------- |
   | A-own 95 / 90   | 30.7 / 18.7 |
   | A-walks 92 / 85 | 85.7 / 70.6 |
   | extra gap 0     | −0.20       |

7. **Conclusion.**
   - **Recipe A does not prevent the collapse.** A-own falls to 30.7%, the same as E29 B with the
     rest recipe (31.8%), and already in round 1. So the cause is not which moments are goals.
     It is what was flagged before running: "0" exists only at the exact moment i = j.
   - **The mechanism, step by step** (this generalises the learner's E34 question about rests):
     1. A practice episode reaches the goal area in about 15 pushes, then HOVERS there for about
        25 pushes. Its moments in the hover are nearly identical: the same place, almost still.
     2. With every moment a goal, the critic sees many pairs (i, j) inside the hover. Only i = j
        gets target 0. Every i < j gets 1 + min V_slow(candidate, goal). Since the real next
        moment and "stay" are both almost the same as z_i, that min is about V(z_i, goal) itself.
     3. The inputs are almost the same, so the network can't tell these pairs apart. It must fit
        "0 with chance p, 1 + V otherwise". So V = (1 − p)(1 + V), i.e. V = (1 − p) / p, with p
        about 1 / (number of hover moments before j). With hovers of 10-25 moments, V is several
        pushes.
     4. Measured: a still dot exactly at the goal reads 4.4 (walks only: 1.9); hovering moments
        read 4.8-5.0 (2.0). Near looks as far as far, so the planner loses its slope (outer pins
        21%).
     5. In walks the same clash exists but is short: rests are 3 moments. So the damage is
        small; it is the known offset at the goal. Own episodes stretch it to 25 moments.
        The learner's concern about near-identical states getting different targets was right. It
        is the core problem, and it is in the TD target, not in the rests.
   - **Recipe A is also worse WITHOUT own episodes.** A-walks r3 reaches 85.7 / 70.6, against the
     rest recipe's 92.8 / 87.2 in the same loop (E32 self r3, deterministic per seed). So the
     default stays the rest recipe; A is not adopted.
   - **What a fix needs, without a threshold:** the critic must give the SAME answer, 0, for
     "this state vs itself", and nearly 0 for "this state vs a nearly identical one", by
     construction, not by luck of sampling.
     - Candidate: a critic built as a QUASIMETRIC. Its output is always >= 0, exactly 0 for a
       state and itself, and obeys the triangle inequality (QRL, Wang et al. 2023; metric
       residual networks). Nearly identical z's then get nearly 0 through continuity. The learned
       representation decides what "close" means; no hand-set radius.
     - Not tested; next decision for the learner.
8. **Method lesson.**
   - A caveat written before running ("0 still exists only at i = j") predicted the outcome
     better than the hoped-for fix did. When a change leaves the suspected root cause untouched,
     expect the failure to stay, and test the root cause directly first.

## E36. Quasimetric critic (QRL) vs the TD rest recipe, Two-Room round 0, walks only, 5 seeds (2026-11-19) `experiments/qrl_critic.py`

1. **Problem seen** (E35): the TD target gives "0" only at the exact goal moment. Near-identical
   hovering moments get 0 OR 1 + V, so V blows up (4.4 at the goal itself) and the critic
   collapses when it learns from own episodes. Recipe A, which only changes which moments are
   goals, doesn't touch this.
2. **Suspected cause:** the self-copying target with an exact-index zero, not the data recipe.
3. **Change:** replace the TD critic by a quasimetric critic trained by QRL (explained slowly
   in `docs/CRITIC-QRL.md`; toy in `experiments/toy_quasimetric.py`).
   - Built so that d(z, z) = 0, d >= 0, the triangle rule holds and one-way is allowed, for any
     weights.
   - Trained by two forces: every one-push link (real next moment + 8 imagined, the same as
     TD's candidates) costs <= 1; random pairs of moments are pulled apart (saturating at 20).
   - The multiplier adjusts itself. Goals = any moment (generality, as the learner prefers).
   - **Design:** paired, as E34. The E30 N100 world model, the same 3000 walks.
     - R = the TD rest recipe (must reproduce 77.0 / 72.3).
     - Q = QRL.
     - The 200 Two-Room tasks; E34's value states and truth.
   - **Looks:**
     - training time (R vs Q);
     - goal-format check: d(rest-end moment's z, its task-goal-format z), both ways, about 0
       expected.
   - **Learner's prediction** (run started before the predictions were written, by the
     learner's choice, to save waiting. They are written before the results are SEEN; the
     numbers are held back until then):
     - Q reached 85% vs R 77%; Q still 80% vs R 72.3%.
     - Q's extra gap at 0.3: 0.
     - Q training time vs R: about the same or quicker (maybe due to less critic calling times).
4. **Rules set before running** (mean over 5 seeds):
   - **NO HARM:** Q reached >= R reached − 2. Calibration caveat as in E34: critic-only noise is
     unmeasured; a miss by a few points needs a second look.
   - **STILL NOT WORSE:** Q still >= R still − 2 (recipe A lost 6.8 here).
   - **VALUES HONEST** (two-sided): |Q extra gap at 0.3| < 0.5 push.
   - Next, whatever the result: E37 = Q + own episodes (the collapse test, and the learner's
     "general first, then adapt" test).
5. **What will be done.** 5 seeds as parallel processes. Time per seed: world model (about
   1.5 min) + R (about 6 min) + Q (about 6 min) + 2 evaluations. About 20-25 min.

6. **Result.** 5 seeds in parallel. R reproduces E34 R exactly in every seed. Full output:
   `out/e36_summary.txt`.

   | critic              | reached  | still    | same room | door straight | detour | inner pins | outer pins | train time (s) |
   | ------------------- | -------- | -------- | --------- | ------------- | ------ | ---------- | ---------- | -------------- |
   | R (TD, rest recipe) | 77.0     | 72.3     | 80.2      | 82.9          | 71.2   | 9.2        | 5.0        | 210            |
   | Q (QRL)             | **64.7** | **43.5** | 65.9      | 70.5          | 61.6   | 8.5        | 8.5        | **1167**       |

   Per seed:

   | critic | reached                          | still                            |
   | ------ | -------------------------------- | -------------------------------- |
   | Q      | 57.0 / 65.5 / 73.0 / 77.0 / 51.0 | 34.5 / 46.5 / 52.0 / 51.5 / 33.0 |

   Values (dots at a goal moving at speed s):

   | speed | truth | R    | R gap | Q        | Q gap |
   | ----- | ----- | ---- | ----- | -------- | ----- |
   | 0     | 0.00  | 2.40 | 2.40  | **0.65** | 0.65  |
   | 0.1   | 1.00  | 3.08 | 2.08  | 0.70     | −0.30 |
   | 0.2   | 1.83  | 4.01 | 2.18  | 0.72     | −1.11 |
   | 0.3   | 1.45  | 4.60 | 3.15  | 0.96     | −0.49 |

   Extra gap at 0.3: R +0.75, Q **−1.14**. Goal-format check: 0.05 one way, 0.04 back. A
   rest-end moment and its task-goal format are the same point to Q, as intended.

   Rules:
   - NO HARM: **NO** (−12.3).
   - STILL NOT WORSE: **NO** (−28.8).
   - VALUES HONEST: **NO** (−1.14).

   Learner's predictions vs result:

   | prediction                        | result                     |
   | --------------------------------- | -------------------------- |
   | Q 85 / 80 vs R 77 / 72.3          | 64.7 / 43.5 vs 77.0 / 72.3 |
   | extra gap 0                       | −1.14                      |
   | training time the same or quicker | 5.5x SLOWER                |

7. **Conclusion.**
   - **QRL as built here is clearly worse, and the failure has a specific shape.**
     - Its distance is right at the goal: 0.65 for a still dot, where R gives 2.40 and the truth
       is 0.
     - But it is nearly FLAT nearby: a dot at the goal moving at 0.3 reads 0.96, while the truth
       is 1.45 pushes.
     - It hardly tells "here and still" from "here and moving". So the planner sees almost no
       value in stopping: still 72 -> 44%. Reaching suffers less (77 -> 65%).
   - **Likely cause (a hypothesis, not tested): the spread force hardly reaches SHORT distances
     in a continuous world.**
     1. Spread pulls on RANDOM pairs of moments. Among 90,000 moments spread over two rooms,
        almost all random pairs are many pushes apart. Pairs 1-2 pushes apart, like "at the goal
        moving" vs "at the goal still", are almost never drawn.
     2. The constraint (each link <= 1) only pushes DOWN. So near the goal nothing pushes the
        distance up to its true value, and it stays compressed.
     3. In the toy this could not show: 6 discrete states, so random pairs covered every
        distance, near ones included. The toy was easy on exactly the property that failed.
   - **My cost estimate was wrong:** Q took 5.5x longer than R (about 19 vs 3.5 min in the same
     parallel run), not "the same order". The constraint runs phi forward and backward on 9,216
     links every step; R's 9 critic calls per example are forward-only (no gradient).
     `docs/CRITIC-QRL.md` Q.8 is corrected.
   - **Settled:** the built-in anchor works. d(goal, goal) is close to 0 (0.65 vs R's 2.40) and
     the goal formats agree (0.05). What is missing is local resolution, not the anchor.
   - **Next candidates** (learner decides):
     - (a) **Keep TD's targets, change only the network to a quasimetric** (TD with a
       quasimetric critic, as metric residual networks are used).
       - TD's step-by-step targets gave good LOCAL structure; the anchor and triangle rule come
         from the network's shape.
       - The E35 blow-up needs the network to say "near-identical states are several pushes
         apart". A quasimetric network can hardly say that (d(z, z) = 0, smoothness), so the
         (1 − p) / p loop has nowhere to go.
       - Same cost as TD.
     - (b) Fix QRL's locality: also draw spread pairs from NEAR moments of the same walk. A
       design change on top of a method that is already 5.5x slower.
     - (a) is the smaller step and keeps what worked.
8. **Method lesson.**
   - A toy must share the property that could break at scale. Here: how often random pairs are
     close, in a continuous space with 90,000 points vs 6 discrete states. The toy showed the
     anchor and stitching (true), and hid the locality problem.
   - Time estimates from a lone 1000-step test don't hold in a 5-process parallel run. Measure
     the ratio against the baseline in the same run.

## E37. QRL with LOCAL spread pairs, Two-Room round 0, walks only, 5 seeds (2026-11-19) `experiments/qrl_local.py`

1. **Problem seen** (E36): QRL's distances near the goal are nearly flat. A dot at the goal
   moving at 0.3 reads 0.96, but the truth is 1.45, and "still" collapses 72 -> 44%.
2. **Suspected cause** (learner and Claude): spread pulls on random pairs over 90,000 moments,
   which are almost never close. Short distances get no upward pull; the constraint only pulls
   down. The same kind of failure as E26, E32 and E35: the training distribution decides what
   gets learned.
3. **Change** (learner's choice; keep QRL clean, fix it where its theory says): half of the
   spread pairs are LOCAL, two moments of the same walk 1-10 moments apart, in random order.
   The other half stay random, as in E36.
   - QRL's theory allows any distribution of spread pairs. The optimum is still the fewest
     pushes for every pair the links connect. Only which pairs get pulled, and how hard,
     changes.
   - Everything else is identical to E36's Q. R and Q of E36 are deterministic per seed and are
     reused, not rerun.
   - **Risk, said before running:** local pairs also pull on near-identical moments, like
     consecutive rest moments now, or hover moments later in own episodes. If the network
     separates them, "time passing read as distance" comes back.
     - Look: **rest pairs** = d between two consecutive near-still moments (speed <= 0.025)
       of a rest. Truth: 1 push of waiting, and almost the same state.
     - It matters most for the next step (own episodes).
   - **Looks:**
     - values at 5k / 10k / 20k steps (are 20k steps needed? QRL is 5.5x slower than TD);
     - training time;
     - the goal-format check.
   - **Learner's prediction** (run started first, by the learner's choice; predictions are
     written before the learner reads the results):
     - QL reached 85%, still 80% (R 77.0 / 72.3; Q 64.7 / 43.5).
     - QL's extra gap at 0.3: 0 (Q −1.14).
     - Rest pairs d: 0.
4. **Rules set before running** (mean over 5 seeds):
   - **LOCALITY FIXED** (two-sided): |QL extra gap at 0.3| < 0.5 push.
   - **NO HARM:** QL reached >= 75.0 (R − 2).
   - **STILL NOT WORSE:** QL still >= 70.3 (R − 2).
5. **What will be done.** 5 seeds in parallel, world model + QL only. About 20-25 min.

6. **Result.** 5 seeds in parallel. Full output: `out/e37_summary.txt`.

   | critic                     | reached  | still    | same room | door straight | detour | inner pins | outer pins | train time (s) |
   | -------------------------- | -------- | -------- | --------- | ------------- | ------ | ---------- | ---------- | -------------- |
   | R (TD, E36)                | 77.0     | 72.3     | 80.2      | 82.9          | 71.2   | 9.2        | 5.0        | 210            |
   | Q (QRL random pairs, E36)  | 64.7     | 43.5     | 65.9      | 70.5          | 61.6   | 8.5        | 8.5        | 1167           |
   | **QL (QRL + local pairs)** | **70.8** | **47.2** | 72.7      | 75.2          | 67.0   | 7.4        | 8.1        | 1107           |

   QL per seed, reached: 73.0 / 70.5 / 76.5 / 79.0 / 55.0. Still: 52.0 / 47.0 / 49.0 / 54.0 /
   34.0.

   Values (dots at a goal moving at speed s):

   | speed | truth | R    | Q    | QL   |
   | ----- | ----- | ---- | ---- | ---- |
   | 0     | 0.00  | 2.40 | 0.65 | 0.80 |
   | 0.1   | 1.00  | 3.08 | 0.70 | 0.83 |
   | 0.2   | 1.83  | 4.01 | 0.72 | 0.85 |
   | 0.3   | 1.45  | 4.60 | 0.96 | 1.15 |

   Extra gap at 0.3: R +0.75, Q −1.14, QL −1.10.

   QL values over training (speed 0 / 0.1 / 0.2 / 0.3):

   | steps | values                    |
   | ----- | ------------------------- |
   | 5k    | 0.64 / 0.70 / 0.71 / 0.96 |
   | 10k   | 0.74 / 0.78 / 0.81 / 1.07 |
   | 20k   | 0.80 / 0.83 / 0.85 / 1.15 |

   The whole curve rises slowly; its shape stays the same.

   Goal-format check 0.06 / 0.05. **Rest pairs: d = 0.11** (all seeds 0.10-0.11).

   Rules:
   - LOCALITY FIXED: **NO** (−1.10).
   - NO HARM: **NO** (70.8 < 75.0).
   - STILL NOT WORSE: **NO** (47.2 < 70.3).

   Learner's predictions: written separately, before the learner read these results.

7. **Conclusion.**
   - **Local pairs helped a little, and did not fix the flatness.**
     - Reached 64.7 -> 70.8, still 43.5 -> 47.2: both still far below TD.
     - The near-goal value curve is as flat as before. From still to moving at 0.3 it rises 0.35
       (QL) vs 0.31 (Q); the truth rises 1.45.
     - So "random pairs are never close" was at most a small part of the cause. The hypothesis
       from E36 is mostly refuted.
   - **The risk didn't show:** consecutive near-still rest moments stay 0.11 apart. Local pairs
     did not separate near-identical moments.
   - **Training length:** the curve keeps rising slowly but keeps its shape. More steps would
     not fix it, and 5k steps already show the final shape. Useful for cost: diagnosis runs can
     use 5k steps (4x cheaper).
   - **Candidate causes, not tested** (the next run should tell them apart, not guess):
     1. **The pairs that matter are still missing.** Local pairs differ mostly in POSITION (a walk
        moves about 0.1 per push). "Same place, different speed" pairs, the ones that decide
        stopping, are rare even among local pairs.
     2. **What QRL measures differs from our truth.** QRL learns pushes to the EXACT goal
        state. Our truth counts "within 0.05 and slow" as arrived. A dot that has just stopped
        is 0 by our truth but about 1 push from the exact "frame twice" goal state. That
        explains part of the 0.80 at speed 0, not the flat slope.
     3. **Resolution of the network's shape:** a 32-number phi, symmetric part + one max.
   - **Where we stand:**
     - Two QRL experiments, both clearly below the TD rest recipe, each 5x the training cost.
     - The TD rest recipe is still the best critic: 77.0 / 72.3 at round 0, and 92.8 / 87.2 in
       the play loop (E32).
     - The open problem (critic from own episodes) is unchanged.
8. **Method lesson.**
   - Before a second fix, measure the thing the first fix assumed. E36's conclusion said
     "likely cause: random pairs never close". A cheap check, how often local pairs differ in
     speed at the same place, could have tested that before a 20-minute run.
   - Also: save trained weights (here the QRL critic), so a diagnosis can reuse them instead of
     retraining.

## E38. Three single-cause checks on the critic: link spread, QRL capacity, TD capacity, Two-Room round 0, 5 seeds (2026-11-19) `experiments/critic_capacity.py`

1. **Problem seen.**
   - QRL is clearly worse than TD in behaviour (E36: 64.7 / 43.5; E37 with local pairs:
     70.8 / 47.2; TD: 77.0 / 72.3).
   - Learner's critique (2026-11-19):
     - The value-gap test is not valid: the planner needs only order and relative margins, so
       a raw gap mixes scale with shape.
     - My E37 locality fix wasn't the one the reasoning points to.
     - Network capacity was never checked for ANY part.
2. **Candidate causes**, each tested by exactly one variant against its own baseline:
   - (a) **The one-push links are never pulled up to 1** (learner's idea). Spread on the step's
     own links (real next + imagined), half the spread pairs.
   - (b) **QRL's network is too small:** phi 4x wider (hidden 512).
   - (c) **The TD critic's size matters at all:** width 256 and 64 vs 128.
3. **Design.**
   - The same E30 N100 world model and walks for all.
   - Critics:
     - **R** = TD, width 128, 20k steps (must reproduce 77.0 / 72.3);
     - **TD256**, **TD64**;
     - **Q5k** = E36's QRL at 5k steps (E37 showed the shape is final by 5k); the baseline for
       QK5k and QW5k;
     - **QK5k** = QRL, half the spread pairs = links;
     - **QW5k** = QRL, phi 4x wider.
   - Weights saved (`out/cache/e38/`).
   - **Valid value tests** (looks, no rule):
     - NEAR: on the 256 dots at a goal moving at 0-0.3, the rank correlation (Spearman) with
       the truth, and the R² after the best fit a x critic + b (scale and shift removed);
     - FAR: on 400 pairs of still states anywhere, the rank correlation between the critic and
       the shortest path length around the wall.
   - **Learner's prediction** (written while the run goes, before reading the results):
     - QK5k vs Q5k still: better.
     - QW5k vs Q5k still: better.
     - TD256 / TD64 vs R reached: 256 better, 64 worse.
     - Park QRL? probable, but let's check the result.
4. **Rules set before running** (mean over 5 seeds):
   - **LINK SPREAD HELPS:** QK5k − Q5k still >= +5 AND higher in at least 4 of 5 seeds.
   - **QRL CAPACITY HELPS:** QW5k − Q5k still >= +5 AND higher in at least 4 of 5 seeds.
   - **TD CAPACITY MATTERS:** TD256 or TD64 differs from R by 5 or more points reached, either
     way.
   - **PARK QRL:** if the best QRL variant's still < R still − 2, park QRL. Keep the TD rest
     recipe and return to "critic from own episodes" when a harder world needs it.
5. **What was done.** 5 seeds in parallel, 6 critics each. About 40 min.

6. **Result.** R reproduces E34/E36 exactly. Full output: `out/e38_summary.txt`.

   | critic | reached | still | detour | NEAR rank | NEAR fit R² | FAR rank | train time (s) |
   |---|---|---|---|---|---|---|---|
   | R (TD, 128) | 77.0 | 72.3 | 71.2 | 0.67 | 0.46 | 0.94 | 245 |
   | TD256 | 76.5 | 71.7 | 70.6 | 0.68 | 0.47 | 0.93 | 415 |
   | TD64 | 75.2 | 70.2 | 66.5 | 0.66 | 0.44 | 0.94 | 167 |
   | Q5k | 63.3 | 41.1 | 59.5 | **0.12** | **0.01** | 0.92 | 302 |
   | QK5k (link spread) | 57.1 | 37.6 | 54.3 | 0.21 | 0.04 | 0.92 | 272 |
   | QW5k (4x wider) | 58.1 | 37.9 | 56.1 | 0.09 | 0.01 | 0.92 | 1347 |

   Per seed, still:

   | critic | still |
   |---|---|
   | Q5k | 31.0 / 44.5 / 54.0 / 47.5 / 28.5 |
   | QK5k | 32.0 / 42.0 / 45.5 / 47.0 / 21.5 |
   | QW5k | 32.5 / 40.5 / 44.0 / 44.5 / 28.0 |
   | R | 75.0 / 63.5 / 75.0 / 82.5 / 65.5 |

   Rules:
   - **Correction (2026-11-19, found while drawing heat maps):** NEAR rank first computed with
     ties broken by order. The truth is whole pushes (0 / 1 / 2), full of ties, so that lowered
     every critic's number. The table above uses averaged ranks for ties; first-run values were
     TD 0.52 / 0.54 / 0.52, QRL 0.09 / 0.15 / 0.07. The verdict doesn't change.
   - LINK SPREAD HELPS: **NO** (−3.5; higher in 1 of 5 seeds).
   - QRL CAPACITY HELPS: **NO** (−3.2; 1 of 5).
   - TD CAPACITY MATTERS: **NO** (TD256 −0.5, TD64 −1.8).
   - PARK QRL: **PARK** (best QRL still 41.1 vs 70.3 needed).

   Learner's predictions vs result:

   | prediction | result |
   |---|---|
   | QK better | worse |
   | QW better | worse |
   | TD256 better, TD64 worse | both about the same |
   | park probable | park |

7. **Conclusion.**
   - **The valid tests locate QRL's failure precisely, and confirm it independently of the
     invalid gap test.**
     - FAR, ordering over long distances: QRL is as good as TD (0.92 vs 0.94).
     - NEAR, ordering among dots at the goal moving at different speeds: QRL has almost none
       (rank 0.09-0.21, fit R² about 0). TD has a fair amount (0.67, R² 0.46).
     - So QRL gets "how far across the rooms" right and "how settled at the goal" wrong. That
       is exactly what "reached" (−14) and "still" (−31) show.
   - **Neither link spread nor a 4x wider phi fixes it.** Both are slightly worse, and the wider
     one costs 4.5x the time. So neither "the links are never pulled up" nor "too little
     capacity" is the cause, at least in these forms.
   - **The TD critic's width doesn't matter** in 64-256 (all within 2 points). Capacity is not
     what limits the critic we use. The encoder and predictor widths remain unchecked.
   - **Decision by rule: QRL is parked.**
     - Kept: its explainer and code (`docs/CRITIC-QRL.md`, `jepa/cost.py`), the toy, and the
       E36-E38 findings.
     - Why QRL can't order near-goal states is still unknown. A reason to reopen: a world where
       TD's exact-index zero blocks progress we need.
   - **Still open:**
     - TD's NEAR ordering is moderate (0.67), so the critic we trust is imperfect exactly where
       "still" is decided. This may be part of the gap "reached" 92.8 vs "still" 87.2
       in the play loop (E32).
     - The critic from own episodes (E29 B, E35) is unchanged.
8. **Method lesson.**
   - Ordinal and fit-after-rescaling tests separated "far ordering" from "near ordering" in one
     look. The raw gap test could not. Use them as the standard value check from now on
     (MILESTONE toolkit).
   - Three causes tested in one run, each against its own baseline, gave three clean answers for
     about 40 minutes. Better than one fix per run.

## E39. Under-trained or systematic? TD and QRL critics over training, Two-Room round 0, seeds 0 and 1 (2026-11-19) `experiments/critic_training_length.py`

1. **Problem seen.**
   - The TD critic's near-goal ordering is moderate (E38: rank 0.67). QRL's is almost absent
     (0.12), though both get far ordering right (0.92-0.94).
   - Learner's question: is the near-goal structure not yet formed (too few steps), or does
     the training method or data make it wrong however long we train?
2. **Candidate explanations, with studies that predict each:**
   - **Spectral bias** (Rahaman et al. 2019): sharp, fast-changing detail is learned last.
     Predicts: near ordering keeps improving with more steps.
   - **Implicit under-parameterization** (Kumar et al. 2021): with bootstrapped (TD) targets,
     features lose expressiveness over training. Predicts: TD gets WORSE with more steps.
   - **Systematic:** neither. It plateaus below the truth.
3. **Test.**
   - The same world model and walks as E30 N100 / E38. TD and QRL each trained to 40k steps (2x
     the usual 20k).
   - Snapshots at 1.2k, 2k, 5.2k, 10k, 20k, 40k steps, each with:
     - NEAR rank and fit R², and FAR rank (E38 tests, ties averaged);
     - the goal-A position map and velocity map (heat-map strips).
   - Behaviour (reached, still) at 2k, 10k, 20k, 40k.
   - 2 seeds (0 and 1). No prediction (learner's choice).
4. **Rules set before running** (per critic, mean over the 2 seeds):
   - **STILL LEARNING:** NEAR rank at 40k >= NEAR rank at 20k + 0.10.
   - **DEGRADES:** NEAR rank at 40k <= its best snapshot − 0.10, OR reached at 40k <= reached at
     20k − 5.
   - **PLATEAU:** neither. More training neither helps nor hurts; the near structure is set by
     the method or data, not by training length.
5. **What was done.** 2 processes, about 45-60 min (QRL at 40k steps is the long part).

6. **Result.** Both seeds ran cleanly. The TD 20k snapshot reproduces E38 R per seed (77.5, 65.0).
   Full output: `out/e39_summary.txt`. Strips (seed 0): `out/e39_training_strips.png`.

   | critic | steps | NEAR rank | NEAR fit R² | FAR rank | reached | still |
   |---|---|---|---|---|---|---|
   | TD | 1.2k | 0.57 | 0.33 | 0.45 | | |
   | TD | 2k | 0.57 | 0.34 | 0.64 | 56.0 | 53.5 |
   | TD | 5.2k | 0.56 | 0.31 | 0.94 | | |
   | TD | 10k | 0.60 | 0.36 | 0.94 | 72.0 | 67.0 |
   | TD | 20k | 0.62 | 0.37 | 0.94 | 71.2 | 69.2 |
   | TD | 40k | 0.66 | 0.41 | 0.93 | 74.2 | 69.2 |
   | QRL | 1.2k | 0.12 | 0.01 | 0.89 | | |
   | QRL | 2k | 0.13 | 0.01 | 0.90 | 53.2 | 34.0 |
   | QRL | 10k | 0.16 | 0.03 | 0.92 | 57.2 | 36.8 |
   | QRL | 20k | 0.15 | 0.03 | 0.93 | 61.3 | 40.5 |
   | QRL | 40k | 0.09 | 0.02 | 0.93 | 61.3 | 41.0 |

   Rules:
   - TD: **PLATEAU** (NEAR 0.62 -> 0.66, below the +0.10 bar; reached 71.2 -> 74.2).
   - QRL: **PLATEAU** (NEAR 0.15 -> 0.09; reached unchanged).
7. **Conclusion.**
   - **The near-goal weakness is systematic, not under-training.**
     - TD's FAR ordering is done by about 5k steps (the strips: noisy at 1.2-2k, smooth by
       5.2k).
     - Its NEAR ordering creeps up only slowly (0.57 -> 0.66 over 40k steps); doubling training
       adds about 3 points of reached.
     - QRL's NEAR ordering never forms (0.09-0.16 at every snapshot), while its FAR ordering is
       there from the start (0.89 at 1.2k).
     - Spectral bias (detail learned late) fits TD's slow creep but doesn't explain QRL. No sign
       of "worse with more training" for TD. QRL's NEAR rank dips at 40k, but within noise for
       2 seeds.
   - **Heat-map strips:** QRL's velocity bowl starts off-centre and slowly moves toward "still"
     over training, yet its NEAR rank on the E38 test states doesn't improve. The two test sets
     differ: the strips use coasting arrivals (zero push), E38's states arrive under a push. So
     QRL seems to mishandle states that arrived under a push. Not tested.
   - **Link to the failure analysis (E30, item 9):** 55% of the newborn's failures are
     near-goal precision (near miss at 1.3 radii, or not settled). The critic's near-goal
     ordering is systematically weak. So it is a plausible cause, but NOT proven: the predictor
     or CEM's precision near the goal could also produce near misses.
   - **Next step (the cheapest test of the assumed cause):** a swap test at the near-miss
     episodes. Replay them with
     - (a) true physics instead of the predictor;
     - (b) a true-state cost instead of the critic;
     - (c) more CEM samples.
     The part whose swap removes the near misses is the cause.

## E40. Swap test on the newborn's near-goal failures: predictor, search, or critic? 5 seeds (2026-11-20) `experiments/swap_near_miss.py`

1. **Problem seen** (E30 failure analysis):
   - 55% of the newborn's (N100) failures are near-goal: near misses (median 1.3 radii) or
     arriving without settling.
   - E38-E39: the critic's near-goal ordering is systematically weak (TD 0.66).
2. **Suspected cause:** the critic. NOT proven: the predictor's imagination or CEM's precision
   near the goal could also make near misses. Test before any fix (method rule).
3. **Test:** replay each failing task in full, swapping one part at a time.
   - **TARGET:** the tasks that ended as near miss or not settled in E30. 17 / 41 / 23 / 20 / 51
     per seed, 152 in all.
   - **CONTROL:** 15 random successes per seed. Do the swaps break successes?
   - **Variants:**
     - BASE (must reproduce E30 on all 200 tasks);
     - RESEED (CEM randomness seeded 1: how many outcomes flip by chance);
     - BIG (CEM 1200 samples instead of 300);
     - TRUE (true physics imagines; the same encoder and critic score);
     - TRUE+BIG (true physics + 600 samples).
   - The critic is E38's saved R, identical to E30's.
   - No prediction (learner's choice).
4. **Rules set before running** (pooled over 5 seeds, on TARGET tasks; fix rate = the share
   ending as success; chance = RESEED's fix rate):
   - **PREDICTOR IS A CAUSE:** TRUE fixes >= 50% AND >= chance + 25 points.
   - **SEARCH IS A CAUSE:** BIG fixes >= 50% AND >= chance + 25 points.
   - **CRITIC IS THE MAIN CAUSE:** TRUE+BIG fixes < 50%. Exact imagination plus stronger search
     still leave most of them, so what remains is what the critic asks for.
5. **What was done.** 5 processes. True imagination re-renders and re-encodes every imagined
   step, about 9 s per planning call for 20 tasks, so about 60-70 min.

6. **Result.** BASE reproduces E30 on all 200 tasks in all 5 seeds. 152 target tasks, 75 control
   tasks. Full output: `out/e40_summary.txt`.

   | variant | success | not settled | inner pin | outer pin | near miss | control kept |
   |---|---|---|---|---|---|---|
   | BASE | 0.0 | 30.9 | 0.0 | 0.0 | 69.1 | 100.0 |
   | RESEED (chance) | 38.8 | 3.3 | 4.6 | 2.0 | 51.3 | 90.7 |
   | BIG (4x search) | 42.8 | 1.3 | 7.2 | 2.0 | 46.7 | 97.3 |
   | **TRUE (true physics)** | **91.4** | 3.9 | 2.0 | 2.0 | 0.7 | 97.3 |
   | TRUE+BIG | 94.7 | 1.3 | 2.0 | 2.0 | 0.0 | 97.3 |

   TRUE per seed: 100 / 88 / 100 / 75 / 94% of the targets fixed.

   Rules:
   - PREDICTOR IS A CAUSE: **YES** (91.4% >= 63.8%).
   - SEARCH IS A CAUSE: **NO** (42.8%, chance 38.8%).
   - CRITIC IS THE MAIN CAUSE: **NO** (TRUE+BIG fixes 94.7%).
7. **Conclusion.**
   - **The near-goal failures come from the PREDICTOR, not the critic.** With true physics
     imagining, the same critic and the same CEM turn 91% of them into successes, and nearly
     all near misses vanish (69% -> 0.7%). Successes are not broken (97% kept).
   - **The critic's moderate near-goal ordering (E38-E39: 0.66) is good enough** once the
     imagination is right. My suspicion (the critic) was wrong. The E38/E39 near-ordering tests
     measured something real, but not the part that decides these failures.
   - **More search doesn't help** (42.8% vs 38.8% by chance).
   - **Near misses are fragile:** a different CEM seed alone fixes 39%. The agent lands on the
     edge of the 0.05 radius, so its imagination is off by about that much near the goal.
   - **Next candidates, each a single cause, all about the predictor near the goal:**
     - (a) **Training length:** JEPA trains only 3000 steps. Never checked.
     - (b) **Width:** predictor and encoder widths are never checked (E38 only checked the
       critic).
     - (c) **Data:** slow, settling states near goals are rare in random records. Play (E32) adds
       them, and E32 self r3 had 92.8 / 87.2. Its failure mix is unknown (no per-task records).
     - Cheapest first: measure the predictor's one-step and 10-step error on near-still states
       vs elsewhere. Then sweep (a) and (b) together, one change per branch.
8. **Method lesson.**
   - The swap test overturned the suspicion that three experiments (E36-E39) had built on.
     Swap tests should come BEFORE building fixes for a part.

## E41. The predictor near the goal: where is its imagination wrong, and do training length or width fix it? 5 seeds (2026-11-20) `experiments/predictor_near_goal.py`

1. **Problem seen** (E40): with true physics imagining, 91% of the newborn's near-goal failures
   become successes. So the PREDICTOR is the cause, not the critic or the search.
2. **Candidate causes**, never checked:
   - (a) training length: JEPA trains only 3000 steps;
   - (b) predictor width: one hidden layer of 128;
   - (c) encoder width: one hidden layer of 256.
   - A data cause (play adds settling states, E32) is not tested here.
3. **Test.**
   - **Measurement** (every model, on its own 200-task episodes, i.e. under the planner's own
     pushes, method rule 3):
     - at every push, the planner's chosen 10-push plan is imagined by the predictor AND run by
       the true physics;
     - position error = the distance between a linear readout of the imagined z and the true
       position, after 1 and after 10 pushes, in world units;
     - binned by the current state: near the goal (< 0.15) vs far, slow vs moving;
     - the readout's own error on true encodings is reported as the floor.
   - **Sweep** (one change each from BASE = E30 N100):
     - STEPS4: JEPA 12000 steps;
     - PRED4: predictor hidden 512;
     - ENC4: encoder hidden 1024.
     - Each gets its own TD rest-recipe critic (same walks, 20k steps).
   - No prediction (learner's choice).
4. **Rules set before running** (mean over 5 seeds):
   - **FIXES NEAR MISSES:** the variant's near-goal failures (near miss + not settled, % of
     tests) <= half of BASE's (15.2% in E30), AND lower than BASE in at least 4 of 5 seeds.
   - **NO HARM:** the variant's reached >= BASE reached − 2.
   - The measurement is a look. It should show whether the error is larger near the goal, and
     whether a variant that fixes failures also shrinks it.
5. **What was done.** 5 processes; per seed, 4 world models and 3 new critics. About 50-70 min.

6. **Result.** BASE reproduces E30 N100 per seed. Full output: `out/e41_summary.txt`.

   | variant | success | not settled | inner pin | outer pin | near miss | reached | near-goal fails |
   |---|---|---|---|---|---|---|---|
   | BASE (3k steps, enc 256, pred 128) | 72.3 | 4.7 | 9.2 | 3.3 | 10.5 | 77.0 | 15.2 |
   | **STEPS4 (12k steps)** | **88.4** | 2.2 | **4.7** | 3.2 | **1.5** | **90.6** | **3.7** |
   | PRED4 (pred 512) | 83.2 | 4.8 | 3.0 | 3.7 | 5.3 | 88.0 | 10.1 |
   | ENC4 (enc 1024) | 72.9 | 4.4 | 11.7 | 4.6 | 6.4 | 77.3 | 10.8 |

   Near-goal fails per seed:

   | variant | per seed |
   |---|---|
   | BASE | 8.5 / 20.5 / 11.5 / 10.0 / 25.5 |
   | STEPS4 | 2.0 / 4.0 / 4.5 / 3.0 / 5.0 |

   Imagined position error along the planner's chosen plan (world units; readout floor about
   0.04-0.05):

   | variant | near goal, 1 push | near goal, 10 pushes | far, 10 pushes |
   |---|---|---|---|
   | BASE | 0.050 | 0.159 | 0.219 |
   | STEPS4 | 0.046 | **0.099** | 0.126 |
   | PRED4 | 0.045 | 0.128 | 0.140 |
   | ENC4 | 0.041 | 0.118 | 0.256 |

   Rules:
   - STEPS4: FIXES NEAR MISSES **YES** (3.7 <= 7.6, 5 of 5 seeds); NO HARM YES.
   - PRED4: FIXES **NO** (10.1, 3 of 5), but reached +11.0.
   - ENC4: FIXES **NO** (10.8, 2 of 5); reached unchanged.
7. **Conclusion.**
   - **The world model was under-trained all along.** Training it 4x longer (3k -> 12k steps,
     nothing else changed) takes the newborn from 77.0 to **90.6% reached** and 72.3 to 88.4%
     success.
     - Near-goal failures drop 15.2 -> 3.7%; inner-wall pins halve (9.2 -> 4.7).
     - That is round 0, random data only: almost the 92.8% that 3 rounds of play reached in
       E32.
     - The 10-push imagination error near the goal drops 0.159 -> 0.099, in line with the
       failures.
   - **A wider predictor helps reached (+11) but not the near-goal failures enough. A wider
     encoder does nothing.** Capacity was not the main limit; training length was.
   - **The 1-push measurement can't resolve the problem:** its error sits at the readout's own
     floor (about 0.05). The 10-push error is the informative one. Near the goal the error is
     NOT larger than far away. The failures happen near the goal because that is where a
     1-radius error decides success.
   - **What this puts in question** (to recheck with the longer training before relying on it):
     - **E30 "transfer helps":** the fine-tuned agent had 3k steps on the point mass + 3k on
       Two-Room, against the newborn's 3k. Part or all of the transfer gain may be "more
       steps". Confounded.
     - **E32 play loop:** self vs control is fair (both 3k steps per round). But the absolute
       gain from play (77 -> 92.8) is measured on an under-trained base. With 12k steps the base
       is already 90.6.
     - **Every experiment since E1 used 3k steps.** Conclusions about the critic (E33-E39) were
       drawn on top of an under-trained world model. E40 showed the predictor was the
       bottleneck.
   - **Next:**
     - (a) find where longer training stops paying (24k, 48k);
     - (b) recheck E30's transfer with matched total steps;
     - (c) rerun the play loop on the better base.
8. **Method lesson.**
   - The cheapest knob (training length) was never swept, for 40 experiments. Any learned part
     should get a training-length check before experiments build on it (now in the toolkit
     habits).

## E42. Where does longer world-model training stop paying, and does the learning rate matter? 5 seeds (2026-11-20) `experiments/training_length.py`

1. **Problem seen** (E41): 4x JEPA steps (3k -> 12k) took the newborn 77.0 -> 90.6% reached.
   Every earlier experiment used 3k. The learning curve (now `jepa/diagnostics.py`) says 3k
   was STILL IMPROVING (last quarter −16%).
2. **Question:** where does it plateau? And the other cheap, usually-large knob, the learning
   rate (fixed at 1e-3 since E1), was never swept.
3. **Design** (one change each from BASE = E41 STEPS4: 12k steps, lr 1e-3; reused, it is
   deterministic):
   - S24 (24k steps);
   - S48 (48k steps);
   - LR3e-4 (12k steps, lr 3e-4);
   - LR3e-3 (12k steps, lr 3e-3).
   - Each world model gets a learning curve on held-out records (24 checkpoints, plateau
     verdict), its own TD rest-recipe critic, and the 200 Two-Room tasks.
   - Also the 10-push imagination error near the goal (E41 measure).
4. **Rules set before running** (mean over 5 seeds):
   - **24k PAYS:** S24 reached >= BASE + 2 AND higher in at least 4 of 5 seeds.
   - **48k PAYS:** S48 reached >= S24 + 2 AND higher in at least 4 of 5 seeds.
   - **LR MATTERS:** either LR variant differs from BASE by 3 or more points reached, either way.
   - Look: does the curve's verdict agree with whether the TASK still gains? That tests the
     learning curve as a cheap stand-in for task runs.
5. **What was done.** 5 processes, 4 world models + 4 critics per seed. About 70-90 min.

6. **Result.** (`out/e42_summary.txt`, curves for seed 0 in `out/e42_curve_seed0_*.png`)

   | variant | reached | success | near-goal fail | inner pin | 10-push error near goal | reached per seed |
   |---|---|---|---|---|---|---|
   | BASE 12k (E41) | 90.6 | 88.4 | 3.7 | 4.7 | 0.099 | 93.5 / 95.0 / 90.0 / **80.0** / 94.5 |
   | S24 | 91.7 | 91.0 | 2.0 | 3.8 | 0.092 | 92.0 / 93.0 / 91.0 / 92.5 / 90.0 |
   | S48 | **93.7** | **91.9** | 2.9 | 2.3 | 0.090 | 93.0 / 92.5 / 96.5 / 94.0 / 92.5 |
   | LR3e-4 | 88.1 | 84.9 | 6.3 | 5.8 | 0.126 | 90.0 / 87.0 / 86.5 / 87.5 / 89.5 |
   | LR3e-3 | 87.1 | 83.5 | 6.5 | 5.9 | blows up in 3 of 5 seeds (> 700) | 85.0 / 90.0 / 89.0 / 83.5 / 88.0 |

   Rules:
   - 24k PAYS: **NO** (+1.1, higher in 2 of 5 seeds).
   - 48k PAYS: **YES, exactly at the threshold** (+2.0 over S24, higher in 4 of 5).
   - LR MATTERS: **YES** (3e-4: -2.5; 3e-3: -3.5). 1e-3 is the best of the three.

   Learning curves (held-out one-step error / var z):
   - It stops falling at about **8k-12k steps** in every run (about 0.0035 at the middle and
     the end of both S24 and S48). After that, train error keeps falling and held-out error
     does not: the train/held-out gap grows from 1.17-1.30 (24k) to 1.34-1.42 (48k).
   - Checkpoint-to-checkpoint noise on the plateau is about ±15%. So the per-seed verdict
     flips between STILL IMPROVING and PLATEAU at random (last-quarter drops from -13% to
     +18% for the same variant).
   - LR3e-4 ends with a held-out one-step error as low as the others (0.0031-0.0035), yet
     reaches 2.5 points less and has a worse 10-push error (0.126).
   - LR3e-3: a noisier curve, gap about 1.0. In 3 seeds the 10-push imagined z leaves the
     region the linear readout knows (errors of hundreds of world units): its rollouts diverge.
7. **Conclusion.**
   - **Longer training: the pre-set rule says 48k pays, but only just.** Against 12k, S48 is
     +3.1 on average but higher in only 2 of 5 seeds. Most of the 12k -> 48k gain is one bad
     seed fixed (seed 3: 80.0 -> 92.5 -> 94.0). The seed-to-seed spread of reached shrinks
     from 5.5 points (12k) to about 1.5 (24k, 48k). Longer training buys **reliability**
     more than average skill.
   - **Learning rate 1e-3 (the default since E1) is the best of the three.** Lower is slower
     and ends worse on the task. Higher makes multi-step imagination unstable.
   - **The one-step held-out curve is NOT a good enough stand-in for task runs** (the planned
     look). Two reasons:
     1. It plateaus at about 12k while the task gains a little up to 48k, and LR3e-4 has the
        same one-step error as the best runs but worse task results. One-step error misses
        what matters: the error after 10 imagined pushes, which the planner uses.
     2. The verdict rule (5% over the last quarter, mean of 3 checkpoints) is too sensitive to
        checkpoint noise on a plateau.
   - **Diagnostics module changed (2026-11-20, after the learner's review):**
     - The held-out **10-push** error (the predictor chained on its own outputs) is now in
       `WorldModelReport`, next to the one-step error.
     - **The verdict is removed.** No single threshold separates "still improving" from
       "plateau" for every curve. Instead, each curve gets a smooth fitted trend (LOWESS: a
       local straight line at each checkpoint) drawn over the raw points, and the trend's
       change over the last quarter is printed as information. The person reading it decides.
   - **Decision:** 48k steps is the new default world-model training (`WM_STEPS` in
     `jepa/agent.py`), open to change later. Older scripts keep their own numbers.
   - **No reason to go past 48k:** held-out one-step error stopped at about 12k and the gap is
     growing (the start of over-fitting on the 30k records).

## E43. Swap test on all failures of the 48k agent: predictor, search, or critic? 5 seeds (2026-11-20) `experiments/swap_failures_48k.py`

1. **Problem seen** (E42): the 48k agent (S48) reaches 93.7% and succeeds on 91.9%. What is
   left, 81 of 1000 tests (5 seeds x 200), has four kinds:
   - **outer-wall pin 29**: stuck against the table edge;
   - **inner-wall pin 23**: stuck against the wall between the rooms;
   - **not settled 18**: reached but still moving at the end;
   - **near miss 11**: stopped within 0.3 of the goal, but not within 0.05.
   - Pins are now the largest kind (52 of 81). In E30 (3k steps), near-goal failures were.
2. **Not known:** which part causes them. The obvious next step, data coverage vs predictor
   capacity, assumes the world model is still to blame. With 48k steps its imagination is much
   better (E41-E42), so the critic or the search may be the limit now. Test before building any
   fix (method rule, E40).
3. **Test:** E40's swap test, on every failure of the 48k agent.
   - **Agent:** E42 S48 rebuilt exactly (every random draw is seeded). Weights cached to
     `out/cache/e43/`. **Check:** BASE must reproduce E42 S48's outcome counts in every seed.
   - **TARGET:** every test that did not end as SUCCESS: 16 / 17 / 9 / 17 / 20 per seed, 81 in
     all.
   - **CONTROL:** 15 random successes per seed, 75 in all. Do the swaps break successes?
   - **Variants**, the same as E40; only the named part changes:
     - BASE (learned imagination, CEM 300 samples);
     - RESEED (CEM randomness seeded 1: how many outcomes flip by chance);
     - BIG (CEM 1200 samples: search precision);
     - TRUE (true physics imagines; the same encoder re-encodes the rendered frames and the
       same critic scores);
     - TRUE+BIG (true physics + 600 samples).
   - What each swap can and cannot show:
     - TRUE replaces the predictor's dynamics only. The encoder and the critic stay. So a
       TRUE fix blames the predictor (or what it learned from the data), not the encoder.
     - The critic is blamed only by elimination: what exact imagination plus stronger search
       leave. There is no critic swap (no exact "there and still" cost exists cheaply).
     - **Added after the start (the learner's catch, thresholds unchanged):** the encoder is
       never swapped. The critic sees only the encoder's z, so "CRITIC IS THE MAIN CAUSE"
       really reads **"critic OR encoder"**. If TRUE fixes most failures, the encoder is good
       enough (TRUE re-encodes true frames with it). If not, a follow-up must separate them:
       a probe of z at the failure states, and a critic trained on the TRUE state with true
       physics imagining (no encoder at all).
     - It cannot say WHY a part fails (data coverage, capacity, training). That is the
       follow-up, once we know which part.
   - No prediction (learner's choice).
4. **Rules set before running** (pooled over 5 seeds, on TARGET tasks; fix rate = the share
   ending as success; chance = RESEED's fix rate). Identical to E40, so the two can be compared:
   - **PREDICTOR IS A CAUSE:** TRUE fixes >= 50% AND >= chance + 25 points.
   - **SEARCH IS A CAUSE:** BIG fixes >= 50% AND >= chance + 25 points.
   - **CRITIC IS THE MAIN CAUSE:** TRUE+BIG fixes < 50%.
   - Look (no rule): the fix rates split by failure kind. The counts are small (11-29 per
     kind), so a kind's rate is uncertain by about ±10-15 points. A part can be to blame for
     one kind and not another (for example: pins from the critic, near misses from the
     predictor).
5. **What was done.** 5 processes. Rebuilding each 48k agent is about 30 min; the true-physics
   replays about 60 min (as E40). About 1.5-2 h.

6. **Result.** BASE reproduces E42 S48's outcome counts in all 5 seeds. 81 target tasks, 75
   control tasks. Full output: `out/e43_summary.txt`.

   | variant | success | not settled | inner pin | outer pin | near miss | control kept |
   |---|---|---|---|---|---|---|
   | BASE | 0.0 | 22.2 | 28.4 | 35.8 | 13.6 | 100.0 |
   | RESEED (chance) | 40.7 | 4.9 | 19.8 | 30.9 | 3.7 | 97.3 |
   | BIG (4x search) | 39.5 | 1.2 | 24.7 | 32.1 | 2.5 | 97.3 |
   | **TRUE (true physics)** | **67.9** | 2.5 | 12.3 | 17.3 | 0.0 | 97.3 |
   | TRUE+BIG | 63.0 | 0.0 | 16.0 | 21.0 | 0.0 | 97.3 |

   TRUE per seed: 78 / 71 / 78 / 59 / 60% of the targets fixed.

   Fix rate by failure kind (no rule; small counts):

   | variant | not settled (18) | inner pin (23) | outer pin (29) | near miss (11) |
   |---|---|---|---|---|
   | RESEED (chance) | 72 | 30 | 24 | 55 |
   | BIG | 89 | 22 | 14 | 64 |
   | TRUE | 89 | 61 | 59 | 73 |
   | TRUE+BIG | 83 | 52 | 55 | 73 |

   Rules:
   - PREDICTOR IS A CAUSE: **YES**, just (67.9% >= 65.7%).
   - SEARCH IS A CAUSE: **NO** (39.5%, chance 40.7%).
   - CRITIC (OR ENCODER) IS THE MAIN CAUSE: **NO** (TRUE+BIG fixes 63.0%).

   Look at the 25 tasks that neither TRUE nor TRUE+BIG fixed:
   - 24 of 25 end pinned against a wall (outer 13, inner 11) under true physics.
   - Their goals sit near the outer edge more often than tasks in general: 16 of 25 within 0.1
     of the edge, against 39% of all 200 tasks. 15 of 25 are cross-room (49% of all tasks).
   - One task (42) fails this way in 3 of the 5 seeds.
7. **Conclusion.**
   - **The 81 failures split roughly in three:**
     - **about 33 are fragile:** a different CEM seed alone turns them into successes. Most
       "not settled" (72%) and near misses (55%) are of this kind. The agent is nearly right
       and lands on the edge of the 0.05 radius.
     - **about 22 more are the predictor's:** true physics fixes them, chance does not. They
       are mostly pins (true physics fixes 61% / 59% of inner / outer pins, chance 30% / 24%).
     - **about 25 are left with exact imagination and 4x search:** almost all pins, with
       goals near the outer edge. These are what the critic, the encoder or an untested
       planner setting (the horizon) asks for.
   - **Compared with E40 (3k world model):** true physics fixed 91% then and 68% now, against
     the same chance level (39-41%). Training the world model longer took most of the
     predictor's share. **The predictor is still a cause, but no longer nearly the only one.**
   - **More search does nothing** (39.5% vs 40.7% by chance). Settled for samples.
   - **The fragile third matters for measuring:** 41% of failures flip on a reseed, so per-seed
     failure counts are noisy (one more reason means over 5 seeds move by 1-2 points).
   - **Next candidates, for the 25 pins left with exact imagination** (one at a time, each
     with true physics imagining, so the predictor is out of the way):
     - (a) **critic vs encoder:** a TD critic trained on the TRUE state (no encoder). If the
       pins go, the encoder's z is the problem; if not, the critic recipe.
     - (b) **horizon:** 10 vs 20 pushes. Escaping a pin may need moving away from the goal for
       longer than 10 pushes.
     - A look first (cheap): the critic's cost along the pinned path for a few of the 25 (is
       the wall position cheaper than the way around?).
8. **Look after the result (no rule; `experiments/pins_critic_look.py`, `out/pins_critic_look.png`).**
   8 of the 25 leftovers replayed with true physics; the critic's cost on still dots around
   each goal.
   - **The "pins" are not stuck far away.** They end **0.050-0.077 from the goal**, pressed
     against the wall next to it, almost still. The goals sit about 0.05 from a wall face or
     the table edge, which is exactly the success radius.
   - **The critic's order is right:** goal (0.2-1.8) < pin (2.0-4.5) < the mirror point at the
     same distance on the open side (3.4-5.3). Around each goal its cost rises with distance.
   - **But it favours the wall side:** the pin costs about what an open point 0.02-0.03 from
     the goal costs, though it is 0.05 away. Against the wall the dot is still for free (E4's
     old "reward hacking", now small).
   - **The gap between pin and success is under one pixel** (1 pixel = 0.032).
   - **Across all 200 tasks**, the 48k agent's failures by the goal's distance from the
     nearest wall:

     | goal distance from a wall | goals | failures per test | of the 81 failures |
     |---|---|---|---|
     | < 0.045 | 58 | 8.3% | 24 |
     | **0.045-0.055** | 15 | **36.0%** | 27 |
     | 0.055-0.07 | 16 | 20.0% | 16 |
     | 0.07-0.1 | 29 | 5.5% | 8 |
     | > 0.1 | 82 | 1.5% | 6 |

     Goals 0.045-0.07 from a wall (31 of 200 tasks) produce 43 of the 81 failures. There the
     wall spot sits right at the edge of the success radius.
   - So the question for the next step is sharper: is it the **encoder** (32x32 pixels can't
     resolve "0.05 from the wall" from "at the wall"), or the **critic recipe** (stillness
     against a wall is cheap)?

## E44. Critic or encoder? A TD critic on the TRUE state, no encoder, 5 seeds (2026-11-20) `experiments/state_critic.py`

1. **Problem seen** (E43 and its look):
   - 25 of the 48k agent's 81 failures stay even with true physics and 4x search. Almost all
     end pressed against a wall, 0.05-0.08 from a goal that sits about 0.05 from that wall.
   - Goals 0.045-0.07 from a wall fail in 20-36% of tests, against 1.5% for open goals.
   - The critic orders goal < pin correctly but rates the wall spot as if it were closer.
2. **Two candidate causes**, not separable by E43 (the critic only sees the encoder's z):
   - **Encoder:** at 32x32 (1 pixel = 0.032), "at the wall" and "0.05 from the wall" differ
     by about one pixel, so z may barely tell them apart. E16 (64x64 cut pins) points this way.
   - **Critic recipe:** the TD rest recipe learns "there and still"; against a wall the dot
     is still for free, so wall spots may be learned as cheap regardless of perception.
3. **Test:** take the encoder out completely.
   - **STATE:** the same TD rest-recipe critic (same walks, same 20k steps, same 8 candidates,
     same width), but its input is the TRUE state (x, y, vx, vy) and the goal is (x, y, 0, 0).
     Candidates and planning use true physics (OraclePredictor). CEM 300 samples, seed 0.
     All 200 tasks, 5 seeds. No pixels anywhere.
   - **STATE-RESEED:** the same with CEM seed 1. Both rules average the two, since 41% of
     failures flip on a reseed (E43).
   - Compared with: the 48k agent (E42 S48, E43 per-task outcomes).
   - What it can and cannot show:
     - It changes perception AND the critic's input format together (4 exact numbers instead
       of 16 learned ones). If wall goals heal, perception is the cause. It cannot say which
       part of perception (resolution, the encoder's training, its width).
     - If wall goals still fail, the cause is in the recipe or the task definition, since
       perception and imagination are then perfect.
   - Smoke check done: a 2000-step state critic trains in 24 s and its cost rises with distance
     from the goal (1.1 at the goal, 1.8 at 0.05, 4.4 at 0.5).
   - No prediction (learner's choice).
4. **Rules set before running** (pooled over 5 seeds, both CEM seeds averaged):
   - **ENCODER IS A CAUSE:** STATE fixes >= 50% of E43's 25 leftovers (those that failed under
     both TRUE and TRUE+BIG).
   - **CRITIC RECIPE IS A CAUSE:** STATE's failure rate on wall goals (0.045-0.07 from a wall)
     is >= 10% AND >= 3x its rate on open goals (> 0.1 from a wall).
   - Both can fire: the encoder and the recipe can each be a cause.
   - Look: STATE's overall success. That is roughly the ceiling of this critic recipe and
     planner, with perfect perception and imagination.
5. **What was done.** Code: `train_td` and `critic_net` gained a true-state option (enc=None,
   D=4); defaults unchanged, tests pass. 5 processes, about 10-15 min each.

6. **Result.** (`out/e44_summary.txt`)

   | agent | success | not settled | inner pin | outer pin | near miss |
   |---|---|---|---|---|---|
   | STATE (true state + true physics, CEM seed 0) | 90.6 | 2.1 | 7.2 | 0.0 | 0.1 |
   | STATE-RESEED (CEM seed 1) | 90.1 | 1.6 | 8.3 | 0.0 | 0.0 |
   | 48k agent (E42 S48, pixels + learned model) | 91.9 | 1.8 | 2.3 | 2.9 | 1.1 |

   Failure rate by the goal's distance from the nearest wall:

   | goal distance | goals | STATE | 48k agent |
   |---|---|---|---|
   | < 0.045 | 58 | 13.4% | 8.3% |
   | 0.045-0.07 | 31 | **26.1%** | **27.7%** |
   | 0.07-0.1 | 29 | 4.1% | 5.5% |
   | > 0.1 | 82 | 2.7% | 1.5% |

   Rules:
   - ENCODER IS A CAUSE: **YES** by the rule (STATE fixes 64.0% of E43's 25 leftovers).
   - CRITIC RECIPE IS A CAUSE: **YES** (wall goals 26.1% vs open 2.7%).

   Checks after the rules:
   - **Which tasks fail:** of the 48k agent's 81 failures and STATE's 94 (CEM seed 0), only 20
     are the same tests. 61 fail only for the 48k agent, 74 only for STATE.
   - Correction (the learner's catch): the 48k row first had wrong not-settled / outer-pin /
     near-miss numbers (2.0 / 4.3 / 1.5, summing to 102%); recomputed from `out/e42_seed*.json`.
   - STATE's own two CEM seeds disagree on 47 tests (about half its failures).
   - The learner noted (from the E43 look): the leftover "pins" ended 0.050-0.056 from the goal
     in 6 of 7 cases, i.e. only 0.000-0.006 outside the 0.05 success radius.
7. **Conclusion.**
   - **The first rule fired, but it was a weak rule, and I read it as NOT showing the encoder
     is a cause.**
     - The 25 leftovers were chosen BECAUSE they failed. Any changed system "fixes" many of
       them by chance (regression to the mean): the failures sit on a knife edge, so they flip.
     - The totals show it: with perfect perception and imagination, success is no higher
       (90.4 vs 91.9), and wall goals fail just as often (26.1% vs 27.7%).
     - **Method lesson:** a rule on a set of failures picked from one system needs a
       control, or a comparison of totals. I set it without one.
   - **The wall-goal failures are not caused by perception or imagination:** they stay with
     the true state and true physics. They come from the critic recipe, the planner, or the
     test's definition of success:
     - against a wall the dot is still for free, so "pressed against the wall next to the
       goal" is cheap for the "there and still" cost (now confirmed without any pixels);
     - 31 goals sit 0.045-0.07 from a wall, so the wall spot lands at 0.050-0.056, a hair
       outside the radius. Whether that counts as failure is a choice of the test, not a
       property of the agent.
   - **The remaining failures are mostly borderline:** different systems fail on different
     tests (only 20 in common), and a reseed flips about half. With pixels, a learned model
     and 48k steps, the agent is as good as the same critic and planner with perfect
     perception and physics (91.9 vs 90.4).
   - **So the agent is no longer limited by its world model on these tasks.** What is left is
     the cost (recipe) and how success is scored near walls.
   - **Not settled yet:** how far outside the radius the failures end. Neither E43 nor E44
     stored final distances, only outcome classes. The 7 replayed cases ended 0.000-0.027
     outside.
8. **Method lessons.**
   - Rules on failures selected from one system need a control (regression to the mean).
   - Before trusting a failure kind near a threshold, store the raw measurement (final
     distance and speed), not only the class.
9. **Look after (no rule): final distances** (`experiments/final_distance.py`, the 48k agent
   replayed on all 200 tasks x 5 seeds; reproduces E42 S48 exactly: 91.9%, the same 81
   failures).

   | where the failure ends | failures | of them, goal < 0.1 from a wall |
   |---|---|---|
   | within 0.05, still moving (speed 0.050-0.095; 8 of 18 under 0.06) | 18 | 15 |
   | 0.050-0.055 from the goal | 15 | 15 |
   | 0.055-0.07 | 28 | 28 |
   | 0.07-0.1 | 10 | 10 |
   | 0.1-0.3 | 5 | 3 |
   | more than 0.3 | 5 | 4 |

   - **71 of 81 failures end within 0.1 of the goal, and almost all of those are wall goals.**
     With a radius of 0.06, success would be 95.1%; with 0.07, 96.0%. Wall goals 72 -> 89%.
     Open goals (> 0.1 from a wall) stay at 98.5% at every radius.
   - **10 failures are real misses** (1% of tests):
     - 5 are stuck against the inner wall 0.32-0.44 from the goal: cross-room tasks that did
       not find the door (seeds 0, 1, 2, 2, 4; task 89 twice).
     - 2 are still moving through the door area 0.15-0.18 from the goal at the end.
     - 3 are corner or edge pins 0.08-0.10 from goals near a corner.
   - **0.001 check (the learner's doubt):** moving the dot 0.001 changes one pixel by 1.6% of
     full brightness (0.01: 16%). On paper the frames carry it; in practice it is at the level
     of camera noise and far below the encoder's position readout error (about 0.05, E41).
     The 0.000-0.006 margins of the borderline failures are not practically visible.
10. **Look after (no rule): the 10 far misses** (`experiments/real_misses_look.py`,
    `out/real_misses_look.png`; the replay matches the stored final states exactly). The
    learner's hypothesis: sliding along the inner wall, pushing toward the goal, not seeing the
    wall in front.
    - **Confirmed for the door misses.** In 4 of 5, the planner's chosen plan is IMAGINED going
      straight THROUGH the inner wall to the goal, while really it slides along the wall face.
      The end of the imagined 10-push plan is 0.27-0.43 from where it really ends, for the whole
      episode (typical error elsewhere: about 0.1). The 5th (seed 4 task 42) is the same, on the
      far side of the wall.
    - **The 2 "moving" misses** slide along or dither at the inner wall near the door's corner;
      imagined plans go toward the goal, real ones are deflected (errors 0.05-0.15).
    - **The 3 corner pins:** imagined plans stay near the corner goal; really the dot drifts
      into the corner (error 0.13-0.23).
    - E43 swaps fit: true physics fixes 3 of 5 door misses (two of them resist every search
      change), both moving ones, and all 3 corner pins.
    - **Mechanism: the search exploits the predictor's error at wall contact** (same as E21-E22
      on the open table, rule 3): among 300 plans, those imagined to pass through the wall look
      cheapest, so CEM picks them. A systematic weakness, not a quirk: rare here (1% of tests),
      but it will grow wherever contact is common.
11. **Look after (no rule): how widespread** (`experiments/contact_exploit.py`,
    `out/contact_exploit_summary.txt`). Every push of all 1000 episodes; the CHOSEN plan vs one
    RANDOM plan from the same state (control: model error where nobody selects).

    | current state | pushes | plan-end error, chosen | random | imagined end on the other side of the inner wall: chosen | random |
    |---|---|---|---|---|---|
    | touching the inner wall | 3345 | 0.115 | 0.116 | 16.6% | 11.4% |
    | touching the table edge | 7402 | 0.096 | 0.088 | 0.0% | 6.0% |
    | near a wall (< 0.05) | 4105 | 0.089 | 0.101 | 7.6% | 8.9% |
    | open | 25148 | 0.088 | 0.094 | 2.2% | 7.6% |

    - **Imagination is somewhat worse at the inner wall** (0.115 vs about 0.09 in the open,
      +25%), and the dot touches it often (8% of all pushes). Most of those episodes succeed.
    - **On average the search does NOT pick worse-imagined plans:** chosen and random errors are
      the same in every bin (ratio 0.87-1.10), also in the tail (error > 0.2 at the inner wall:
      13.2% chosen vs 12.6% random). It picks wall-crossing imagined ends a little more often
      (16.6% vs 11.4%; this count also includes real door crossings, so it is an upper bound).
    - **So the 10 far misses are the tail, made persistent:** in a few states the imagination is
      badly wrong (0.27-0.43), and once the dot is stuck, the state stops changing, so the same
      wrong plan is picked push after push. A stuck loop, not exploitation everywhere.
    - Fits play as the fix: a stuck episode feeds exactly those states back into training.



## E45. Play on the well-trained base: does it still help, and does it fix the stuck-at-the-wall misses? 3 rounds, 5 seeds (2026-11-20) `experiments/play_48k.py`

1. **Problem seen** (E44 looks 10-11):
   - 10 of the 48k agent's 81 failures end far from the goal (> 0.1). Most are stuck at the
     inner wall: the chosen plan is imagined going through the wall, while really the dot
     slides along it (imagined vs real plan end 0.27-0.43).
   - Imagination is +25% worse while touching the inner wall (0.115 vs about 0.09 in the
     open). The search does not pick worse-imagined plans on average; the misses are rare bad
     states that become stuck loops.
   - Open question from MILESTONE-2: E32's play gain (77 -> 92.8% reached) was measured on the
     under-trained 3k base. Does play still help a well-trained one?
2. **Hypothesis** (the learner's): let the agent learn from its own failures. Its stuck
   episodes put exactly the states where imagination is wrong into the training data.
3. **Test:** the E32 loop on the 48k base.
   - Round 0 = the 48k agent (E43 cache). Each round, SELF plays 200 TRAINING tasks (not the
     test tasks), adds its episodes to the pool, and retrains the world model from scratch
     (48k steps) and the critic (same walks).
   - CONTROL adds the same number of RANDOM records instead. It separates "own data" from
     "more data".
   - Measured on the 200 test tasks every round:
     - success and reached;
     - far misses (ending > 0.1 from the goal);
     - wall-goal failures (goals 0.045-0.07 from a wall);
     - the chosen plan's imagined-vs-real 10-push end error while touching the inner wall.
   - Check: round 0 must reproduce 91.9% success and 10 far misses.
   - What it cannot show: retraining moves encoder and predictor together (as E32), so it can't
     split a gain between them.
   - No prediction (learner's choice).
4. **Rules set before running** (round 3; 5 seeds; far misses pooled over 1000 tests):
   - **PLAY HELPS:** SELF success - CONTROL success >= +2 points AND higher in >= 4 of 5 seeds.
   - **FIXES FAR MISSES:** SELF far misses <= half of round 0's AND fewer than CONTROL's.
     Low power: about 10 events, so only a large change counts.
   - **WALL IMAGINATION BETTER:** SELF inner-wall-contact error <= 0.8 x round 0's AND lower
     than CONTROL's.
5. **What was done.** 5 processes. 6 retrainings of 48k steps per seed, about 3.5-4 h in all.

6. **Result.** Round 0 reproduces the 48k agent (91.9% success, 10 far misses). Full output:
   `out/e45_summary.txt`.

   | | success | reached | far misses (of 1000) | wall-goal fail | inner-wall imagination error | pool |
   |---|---|---|---|---|---|---|
   | round 0 | 91.9 | 93.7 | 10 | 27.7 | 0.117 | 30000 |
   | self r1 | 92.5 | 93.9 | 7 | 27.7 | **0.085** | 37800 |
   | control r1 | 88.8 | 90.7 | 19 | 40.0 | 0.116 | 37800 |
   | self r2 | 93.3 | 95.3 | 3 | 21.3 | 0.090 | 45600 |
   | control r2 | 89.9 | 91.1 | 10 | 35.5 | 0.112 | 45600 |
   | self r3 | 91.9 | 93.6 | 8 | 29.0 | **0.085** | 53400 |
   | control r3 | 90.0 | 90.7 | 6 | 41.9 | 0.091 | 53400 |

   Per seed success, self r3: 90.5 / 95.5 / 90.5 / 90.0 / 93.0; control r3: 95.0 / 87.0 /
   87.5 / 87.5 / 93.0; round 0: 91.0 / 91.5 / 95.5 / 91.5 / 90.0.

   Rules:
   - PLAY HELPS: **NO** (+1.9 over control, need +2; higher in 3 of 5 seeds).
   - FIXES FAR MISSES: **NO** (8 vs 10 in round 0; control 6).
   - WALL IMAGINATION BETTER: **YES** (0.085 vs 0.117, -27%; control 0.091).
7. **Conclusion.**
   - **Play does what it should to the world model:** imagination while touching the inner
     wall improves 27% already after one round (0.117 -> 0.085). Random data gets there more
     slowly (0.091 only by round 3).
   - **But success does not move:** self stays at 92-93% (round 0: 91.9). E44 already said why:
     with perfect perception and imagination the same recipe gets 90.4%. The world model is no
     longer the limit, so improving it can't raise success much.
   - **The far misses are not fixed** (10 -> 7 -> 3 -> 8): too few events to tell from noise,
     and better imagination on average does not remove the rare stuck states.
   - **Answer to MILESTONE-2's open question:** E32's large play gain (+13 over control) came
     on an under-trained base. On a well-trained base, play's gain to the task is about +2 at
     most, not reliable by the rule.
   - **Unexplained:** control is BELOW round 0 in every round (88.8-90.0 vs 91.9), and its
     wall-goal failures rise (28 -> 40%). More random data of the same kind should not hurt.
     Possibly retraining noise (each retrain is a new draw; round 0 may be a lucky one), so
     "self beats control" may partly be "control unlucky". Not tested.
   - **Wall goals stay at about 21-29% failure for self:** as E44 showed, they come from the
     cost, not the model.
8. **Method notes.**
   - One retraining is one draw. Comparing a branch against a single round 0 mixes the effect
     with draw-to-draw noise; repeated retrains with different data orders would measure it.
   - Time: 4.4 h (16,000 s per seed, 5 in parallel). See the compute profile below.


## E46. Push-T, first world model: the encoder ignores the images (look, seed 0, 2026-11-22) `experiments/pusht_wm_curve.py`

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
   curve cannot see this. Added to `jepa/diagnostics.py`: `input_sensitivity` (z with the move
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

## E47. Why is the T angle missing? SIGReg weight, contact data, and an MLP on true states (looks, seed 0, 2026-11-23) `experiments/pusht_angle.py`, `pusht_predictor_states.py`

1. **Problem** (bring-up, docs/WORLD-PUSH-T.md section 11): the single-frame JEPA encodes the pusher
   (R^2 0.98) and the T position (0.82) but not the T angle, at any level of the encoder, through
   30k steps; supervised, the same CNN learns it (0.97). Explanation offered (not tested): the
   prediction loss doesn't need the angle (the pusher is kinematic, its motion doesn't depend on the
   T; the angle only matters for how the T moves under contact), and SIGReg doesn't care which
   quantities fill z.
2. **One-change looks** (10k steps each, angle error from an MLP probe of (cos, sin); about 90
   degrees = no information):

   | variant | angle error | T position R^2 | pusher position R^2 | e_10 | dimensions used |
   |---|---|---|---|---|---|
   | baseline lam 1 (30k run) | none at any checkpoint | 0.81-0.84 | 0.97-0.98 | 0.15 | 9.5 |
   | lam 0.1 | 90 deg | 0.87-0.89 | 0.56-0.59 | 0.26 | 4.3 (at 5k: 3.0, e_10 112: collapse) |
   | lam 10 | 74 deg | 0.88 | 0.34-0.43 | 1.16 | 11.1 |
   | 90% pokes (T moves in 61% of moves, was 51%) | 88 deg | 0.84 | 0.99 | 0.20 | 8.6 |

   - **Neither the SIGReg weight nor more contact data brings the angle in.**
   - lam 0.1 collapses early (as E1 on the point mass); lam 10 keeps more dimensions but loses the
     pusher and long-horizon prediction (e_10 1.16). lam 1 stays the best of the three.
   - More pokes raised T motion only from 51% to 61% of moves; a stronger contact share was not
     tested.
3. **Predictor representability: the same residual MLP on TRUE states** (x = pusher xy, velocity,
   T xy, cos a, sin a; trained on the 30k moves; held-out 400 trajectories):

   | training | T position, 10 moves, where the T moved | T angle, 10 moves | pusher, 10 moves |
   |---|---|---|---|
   | 20k steps, width 256 | 64 u (worse than "T stays", 51 u) | 25.7 deg ("T stays" 19.7) | 14 u |
   | 100k steps, width 256 | 29 u | 11.1 deg | 9.7 u |
   | 100k steps, width 1024 | 27 u | 10.7 deg | 5.2 u |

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

## E48. LeWM's latent (D 192, BatchNorm projector, 1024 directions, lam 0.1) and the first planning evaluation (looks, seed 0, 2026-11-23) `experiments/pusht_angle.py lewm_latent`, `pusht_eval.py`

1. **Question** (after reading LeWM, whose latent encodes the T angle, MLP probe r 0.990): is our
   latent too small? LeWM uses D = 192 and finds performance saturating only above ~184; ours was
   16, inherited from the point mass and never checked.
2. **Change (one, "LeWM's latent"):** D 192; encoder head Linear -> BatchNorm(2048) -> GELU ->
   Linear (LeWM's projector); SIGReg with 1024 directions, lam 0.1. Everything else as the bring-up
   (64 px CNN, history-2 residual MLP predictor, 30k exploration moves, 10k steps).
3. **Planning evaluation built** (`jepa/plan_eval.py`, LeWM's protocol: 50 held-out tasks, goal 25
   moves after the start, start not already a success; MPC + CEM 300 x 30 rounds, top 30, horizon
   25, execute 5, budget 50; cost on the last imagined latent vs E(goal frame)).
4. **Results:**

   | model | angle error (probe) | T position R^2 | pusher position R^2 | e_10 | dims used | success (DINO-WM test) | T only |
   |---|---|---|---|---|---|---|---|
   | bring-up, D 16, 30k steps | none | 0.81-0.82 | 0.97-0.98 | 0.15 | 9.5 of 16 | 2% | 16% |
   | LeWM's latent, D 192, 10k steps | 88 deg (none) | 0.86-0.87 | 0.99 | 0.08 | 5.5 of 192 | 2% | 12% |

   - **The latent size is not the cause.** With D 192 the angle is still absent, and z uses only
     5.5 dimensions (SIGReg about 20x its floor): a bigger space was not filled.
   - Planning fails either way (the T ends a median 43-60 u and 26-31 degrees from the goal):
     without the angle, goals that need turning can't be planned.
5. **LeWM differences still untested:** data (20,000 expert episodes, about 3.9M frames, the T
   pushed and turned on purpose, vs our 30k exploration moves where a moved T turns a median 3.5
   degrees), frameskip 5, a transformer predictor with AdaLN, ViT at 224 px, training length.

## E49. Overnight: frameskip 5, turning exploration, 5x data, and all three together (looks, seed 0, 2026-11-23/24) `experiments/pusht_angle.py fs5|turn|data150k|combo`

1. **Question:** E48 left the LeWM differences in data and prediction step. Each is one change from
   the bring-up model (D 16, lam 1, 10k steps), then all together (20k steps).
2. **Results** (angle error from an MLP probe of (cos, sin): about 90 degrees = no information;
   planning: the same 50 tasks for every model, LeWM's protocol, success latched / T only):

   | variant | T turns when moved (median) | angle error | T position R^2 | pusher R^2 | e_10 | dims used | success | T only |
   |---|---|---|---|---|---|---|---|---|
   | bring-up (30k steps), re-evaluated | 3.5 deg | none | 0.81-0.82 | 0.97-0.98 | 0.15 | 9.5 | 2% | 16% |
   | LeWM's latent (E48), re-evaluated | 3.5 deg | 88 deg | 0.86-0.87 | 0.99 | 0.08 | 5.5 of 192 | 0% | 12% |
   | A: frameskip 5 | 3.5 deg | 87 deg | 0.84-0.85 | 0.98-0.99 | 0.57 (50 moves) | 8.2 | 2% | 16% |
   | C: turning exploration | **3.7 deg** | 88 deg | 0.82-0.86 | 0.98 | 0.26 | 11.1 | 2% | 10% |
   | B: 150k moves (5x) | 3.5 deg | 89 deg | 0.84-0.86 | 0.99 | 0.10 | 9.1 | 0% | 2% |
   | all three, 20k steps | 3.7 deg | 90 deg | **-0.20 to 0.10** | 1.00 | 0.05 (50 moves) | 7.5 | 6% | 14% |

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

