# Experiments log

Every experiment: the question, why it matters, what was done (plain words), the result, and
what I concluded. Newest at the bottom. Scripts are in `experiments/` (run from the repo
folder with `PYTHONPATH=. .venv/bin/python experiments/<name>.py`). Single seed unless stated,
so results are hints, not laws.

**Warning (2026-11-04):** with 20 tasks, a score naturally varies by about ±2 tasks from luck
alone (binomial noise at ~80% success). So differences like 15 vs 17 or 16 vs 17 below are
NOT evidence. Only big gaps (0 vs 16, 13 vs 20) are. Fix: an evaluation with many more
tasks, several training seeds, and results split by task type.

"Reached" = the dot's TRUE position ends within 0.05 of the goal. The 20 goals are always the
same (world seed 7), so numbers across experiments are comparable.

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

## E5. First full run: train, probe, 20 goals (2026-10-29) `run.py`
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

  | | all | wall goal | centre goal | long | short | pinned at wall | far miss > 0.3 |
  |---|---|---|---|---|---|---|---|
  | oracle | 75.0% | 52.9% | 86.9% | 67.6% | 83.2% | 25.0% | 0.0% |
  | learned (3 seeds) | 79.0 ± 1.8 | 62.4 ± 4.4 | 87.9 ± 0.7 | 72.7 ± 4.0 | 86.0 ± 1.8 | 7.8 ± 1.7 | 5.8 ± 1.5 |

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

  | oracle cost | all | wall goal | centre goal | pinned | reached AND still |
  |---|---|---|---|---|---|
  | Euclidean (E10) | 75.0% | 52.9% | 86.9% | 25.0% | 72.5% |
  | critic, MSE | 94.5% | 84.3% | **100%** | 2.5% | 78.0% |
  | critic, asymmetric | **96.0%** | **88.6%** | **100%** | **1.5%** | **84.0%** |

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

  | learned agent cost | all | wall goal | centre goal | pinned | far miss | other miss (centre) | reached AND still |
  |---|---|---|---|---|---|---|---|
  | Euclidean latent | 78.0 ± 2.9 | 61.9 ± 8.8 | **86.7** ± 1.3 | 8.2 | 5.7 | 12.3 | **71.2** |
  | latent IC + critic | 77.2 ± 1.2 | **72.9** ± 3.5 | 79.5 ± 3.1 | 7.0 | **0.5** | 19.2 | 64.8 |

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
