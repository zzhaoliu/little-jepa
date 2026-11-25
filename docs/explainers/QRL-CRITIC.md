# The quasimetric critic (QRL), slowly

> Explainer (2026-11-19, E36), frozen. Code now in jepa/planning/critics.py.

Same style as MILESTONE-1 Part 2 (the TD critic). Code: `Quasimetric`, `train_qrl`,
`QuasimetricCost` in `jepa/planning/costs.py + critics.py`. Teaching toy: `experiments/two_room/toy_quasimetric.py` (run it, and
add `teach` for the trace). First used in E36. Paper: Wang, Torralba, Isola, Zhang, "Optimal
Goal-Reaching Reinforcement Learning via Quasimetric Learning", ICML 2023.

## Q.1 What it has to answer
1. The same question as the TD critic: "from this state, how many pushes until I am at that
   goal state?"
2. Nobody gives it that number. It must build it from its own records, as before.
3. What is new is HOW it builds the number. The TD critic copied targets from its own earlier
   guesses (1 + its own value of the next state). QRL never does that. It shapes a distance
   with two forces and a built-in shape (Q.3, Q.5).
4. Why change (E35):
   - The TD target gives 0 only when the moment IS the goal moment.
   - Near-identical moments (a dot hovering at the goal) get target 0 OR 1 + V, so V grows to
     (1 − p) / p: 4.4 pushes for a dot sitting exactly at the goal.
   - Time passing was being read as distance.

## Q.2 Four rules any "fewest pushes" number obeys, in any world
Call it d(s, g).
1. **d(s, s) = 0.** Zero pushes from a state to itself.
2. **d >= 0.**
3. **Triangle:** d(s, g) <= d(s, m) + d(m, g). A detour through m can't beat the best route.
   Example: if A -> B takes 1 push and B -> D takes 2, then A -> D takes at most 3.
4. **One-way is allowed:** d(a, b) can differ from d(b, a). A dot racing toward a wall reaches
   it in 1 push; getting that speed back the other way takes more.

A distance with rules 1-3 but without symmetry is called a QUASI-metric. The TD critic obeys
none of these rules by itself: in E35 it said 4.4 for "goal to itself"; in the toy it said −1.3
for an impossible move.

## Q.3 The built-in shape (why the rules can't be broken)
1. A small network phi turns a z (16 numbers) into 32 numbers: 16 "position-like" numbers e, and
   16 "one-way" numbers a.
2. d(z, g) = |e(z) − e(g)| + max over k of relu(a_k(g) − a_k(z)).
   - First part: an ordinary distance between the e's. It is symmetric, 0 for the same z, and
     obeys the triangle rule.
   - Second part: for each k, "how much a_k has to RISE to get from z to g". Falling is free.
     The biggest rise counts. It is 0 for the same z, never negative, obeys the triangle rule,
     and is one-way.
   - A sum of two such parts keeps all of it.
3. These hold for ANY weights: before training, during training, and on states never seen.
   Checked by `tests/test_planning.py::test_quasimetric_rules_hold_for_any_weights` (random
   weights, 500 random triples).
4. The toy, after training. The one-way part does the "impossible" work:

   | pair | symmetric part | one-way part | d |
   |---|---|---|---|
   | s0 -> s5 (5 pushes forward) | 5.13 | 0.00 | 5.13 |
   | s5 -> s0 (impossible: no way back) | 5.13 | 86.87 | 92.00 |

## Q.4 The dataset, exactly (Two-Room, E36, seed 0)
- The SAME walks as the TD critic: 3000 walks, 30 pushes each, 15% chance of a 3-push rest
  before each push. States (3000, 31, 4), pushes (3000, 30, 2).
- Encoded once before training (encoder frozen): z (3000, 30, 16), with z of moment t =
  encoder(frames t−1 and t, push t−1). Only this "as seen" format: no special goal format in
  training.
- Walk 0, moments 0-13:

  | moment | push that led here | position | speed |
  |---|---|---|---|
  | 0 | (start) | (0.45, 0.12) | 0.130 |
  | 1 | (−0.26, −0.53) | (0.42, 0.03) | 0.239 |
  | 2 | (−0.68, −0.69) | (0.31, 0.00) | 0.258 |
  | 7 | (+0.72, +0.19) | (0.22, 0.02) | 0.153 |
  | 8 | (0, 0) | (0.26, 0.04) | 0.050 |
  | 9 | (0, 0) | (0.27, 0.05) | 0.016 |
  | 10 | (0, 0) | (0.28, 0.05) | 0.005 |
  | 11 | (−0.31, +0.99) | (0.24, 0.16) | 0.348 |

- **One batch = two kinds of examples:**
  1. **1024 transitions.** A random walk and a random moment t, plus its real next moment t+1
     (e.g. walk 0, t = 8 -> 9). Each one also gets 8 IMAGINED next moments: predictor(z_t,
     push) for "stay" and 7 random pushes. These are the same candidates the TD critic uses.
     So 1024 x 9 = 9216 one-push links per batch.
  2. **1024 random pairs.** Two moments drawn from ALL 90,000 moments: any walk, any order, any
     room. E.g. walk 0 moment 2 and walk 1733 moment 25. No label, no "is it reachable?".
- A task's goal (goal frame twice, zero push) is just what a still moment looks like.
  - Moment 10 above (speed 0.005, after 2 zero pushes) is nearly that format.
  - E36 checks this directly: d between a rest-end moment's z and its task-goal-format z, in
    both directions. Both should be about 0.

## Q.5 Training, step by step
1. **Step 0.** phi is random. All distances are small and roughly in proportion to how
   different the inputs are. Toy: d(s0 -> s5) = 0.27.
2. **Every step:**
   1. Draw a batch (Q.4).
   2. **CONSTRAINT:** for all 9216 links, how much is d(link) above 1? Square it, take the mean:
      the "violation". A link may cost at most 1 push.
   3. **SPREAD:** for the 1024 random pairs, loss = softplus(20 − d). It is large when d is
      small, so it pulls pairs apart, and it fades once d is past about 20 pushes.
   4. **Total loss** = spread + lam x violation. One Adam step on phi only (encoder and
      predictor frozen).
   5. **Multiplier:** lam = max(0, lam + 5 x (violation − 0.001)). If links are too long, lam
      grows, so the constraint gets louder. If they are fine, lam shrinks.
3. **What the two forces do together:**
   - Spread wants every pair far apart. The links can't stretch beyond 1.
   - By the built-in triangle rule, a pair connected by a chain of n links can be at most n
     apart. So spread pushes it up to exactly the shortest chain: the fewest pushes.
   - A pair with NO chain (going backwards in the toy) has no ceiling. Spread pushes it far
     out: "far" or "impossible".
   - Ropes picture: knots joined by ropes of length 1 (one per push), and every knot pulled
     away from every other. Each distance ends up as the number of ropes on the shortest
     path.
4. **The toy trace** (walks + hover). Columns: d(s0 -> s1 ... s5), first -> last hover moment
   (truth 0), backwards s5 -> s0 (impossible), multiplier, violation:

   | step | s1 | s2 | s3 | s4 | s5 | hover | s5 -> s0 | lam | violation |
   |---|---|---|---|---|---|---|---|---|---|
   | 0 | 0.05 | 0.10 | 0.16 | 0.22 | 0.27 | 0.00 | 0.22 | 1.0 | - |
   | 50 | 1.20 | 2.50 | 3.81 | 5.12 | 6.32 | 0.02 | 6.38 | 1.0 | 0.0225 |
   | 250 | 1.02 | 2.09 | 3.18 | 4.26 | 5.35 | 0.05 | 21.95 | 16.6 | 0.0030 |
   | 1000 | 1.00 | 2.01 | 3.05 | 4.08 | 5.13 | 0.21 | 68.75 | 19.4 | 0.0014 |
   | 4000 | 1.00 | 2.01 | 3.03 | 4.06 | 5.09 | 0.43 | 91.31 | 25.7 | 0.0011 |

   Read it as a story:
   - **By step 50,** spread has pulled everything apart, too far: 6.32 for a 5-push distance.
     The links are stretched (violation 0.0225).
   - **By step 250,** lam has risen to 16.6 by itself. The constraint pulls the links back to
     about 1, and the chain distances settle on 1, 2, 3, 4, 5.
   - **Backwards keeps growing** (22 -> 69 -> 91): nothing caps it.
   - **The hover pair stays near 0.** Its two observations are almost the same input, and
     d(x, x) = 0 is built in.

## Q.6 What it guarantees, and what it doesn't (said before E36)
1. **Guaranteed by the shape:** d(z, z) = 0, d >= 0, the triangle rule, one-way allowed. For
   every z, seen or not.
2. **No self-copying target:** no "1 + my own value", so no (1 − p) / p blow-up, and no slow
   copy needed.
3. **Not guaranteed:** that two NEARLY identical states read nearly 0.
   - That comes from smoothness of phi, and spread keeps pulling on them.
   - In the toy the hover pair crept up from 0.02 to 0.43 over training (truth 0). Slow, but
     not zero.
   - Watch for this when own episodes are added (E37).
4. **Not guaranteed:** coverage. It only knows the links it is given: recorded pushes and
   imagined ones. With a wrong predictor, an imagined link can be wrong, exactly as for TD.
5. **The goal format** relies on a still moment's z being close to the task-goal z. E36 checks
   it.
6. **Found in E36: local resolution.**
   - Spread pulls on RANDOM pairs. In a continuous world with 90,000 moments these are almost
     always far apart, so short distances (1-2 pushes, e.g. "at the goal moving" vs "at the
     goal still") get almost no upward pull. The constraint only pulls down.
   - Result: near the goal the distance is nearly flat (0.65 still vs 0.96 moving at 0.3;
     truth 0 vs 1.45), and "still" dropped 72 -> 44%.
   - The 6-state toy could not show this: its random pairs covered every distance.

## Q.7 The settings, and how much to worry
| setting | value | what it does | worry |
|---|---|---|---|
| saturation | 20 pushes | spread stops pulling past this | must exceed the longest real distance (tasks need about 5-15 pushes). The one that matters |
| slack | 0.001 | allowed mean squared stretch of a link | low |
| lam step | 5 | how fast the multiplier reacts | low (the toy settled by itself) |
| K | 8 | imagined links per moment (stay + 7 random) | same as TD |
| steps, batch | 20000, 1024 | as TD | low |
| network | 16 -> 128 -> 128 -> 32 | about the size of the TD critic | upgrade only if it can't represent the distances |

## Q.8 Cost
- **Per step:** phi on about 11,000 z's, plus 8 predictor calls on 1024 z's. The TD critic
  also makes 8 predictor calls plus 9 critic calls per example.
- **Estimate before E36** (1 thread, 1000 steps, alone): 18 s, so about 6 min for 20000
  steps. **Wrong.** In E36's parallel run QRL took 1167 s vs TD's 210 s: **5.5x slower.** The
  constraint runs phi forward AND backward on 9,216 links every step; TD's 9 critic calls per
  example are forward only (no gradient).

## Q.9 TD critic vs QRL critic
| | TD critic (E28) | QRL critic |
|---|---|---|
| target | 1 + min V_slow(next) (its own guess) | none: two forces |
| needs a slow copy | yes | no |
| d(goal, goal) = 0 | only learned (0.65-4.4 in practice) | built in, exactly |
| triangle, one-way | not enforced | built in |
| goals in training | rest ends (or any moment, recipe A) | any moment (pairs) |
| an impossible move | invents a number (toy: −1.3) | "far" (toy: 92) |
| hovering own episodes | collapses (E29 B, E35) | to be tested (E37) |
| used by CEM as | critic(z, z_goal) | d(z, z_goal) |
