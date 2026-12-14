# Board: what I know

The knowledge base: what is CONCLUDED, one line each, with the experiments behind it, and what
is still open. Not the current state (STATUS.md) and not the method (docs/PLAYBOOK.md).
Updated when an experiment changes what we know: add a line, or change a status word, never
silently rewrite (a refuted line moves to "Refuted").

Status words: **settled** (solid evidence, would need strong new evidence to change),
**likely** (good evidence, one gap), **open** (question still live), **refuted** (was wrong).

---

## 1. Conclusions, grouped by the problem they answer

Sections A-D come from the point mass (E1-E29); Two-Room's are in E (summary) and
docs/milestones/MILESTONE-2.md; Push-T's in F.

### A. Training the map (encoder + predictor)
- Without SIGReg the encoder collapses to a constant; a near-zero loss can hide it, so always
  watch the spread of z. *(E1, E2)* — settled
- The map is good for PREDICTION, not for DISTANCE: nothing in the loss asks latent distance
  = physical distance. It folds (opposite walls look close) and the fold forms LATE in
  training. *(E6, E7, E8)* — settled
- More training makes the map a worse RULER (latent distance, straight-line read-out of
  position), while prediction keeps improving. It is not a worse map for prediction; it is the
  wrong tool to measure distance with, which is why a critic reads it instead. More data
  changes nothing. *(E8, E15; scope corrected 2026-11-16)* — settled
- Position can be read from z to ~1 pixel; worst ON a wall. More pixels sharpen centre goals
  (93 -> 98.6%) but not wall pins. *(E15, E16)* — settled

### B. The cost (what the planner minimizes)
- **The cost was the bottleneck, not the search or the knowledge.** With true state and true
  physics, a wrong cost tops out at 75%; an honest cost reaches 96%. *(E4, E10, E11)* — settled
- Latent distance as cost is fooled by the fold (far misses) and by "the wall gives stillness
  for free". *(E4, E6, E10)* — settled
- A learned "pushes to go" critic fixes both. Labels from hindsight (where a walk was still
  becomes a goal it reached) need no threshold. *(E11, E13)* — settled
- Thresholds in latent units broke precision near the goal (flat zero ball). Thresholds only
  in meaningful units (pushes). *(E12 vs E13)* — settled
- Labels = first arrival, not any later moment; MSE learns the average, an asymmetric loss
  leans to the minimum. *(E9, E11)* — likely (asymmetric vs MSE is within noise)
- **The step rule (TD) with the best next push beats counted labels on the same data**:
  89.9 -> 97.5% reached, reached-AND-still 84.9 -> 95.5%, 5 of 5 seeds. Same landscape as E13
  (corr 0.97) but without the walks' detours, and "stay" is always a candidate, so an exact stop
  is valued. *(E28)* — settled
- **What the TD critic actually learns** (seed 0, `experiments/point_mass/td_example.py`): the right ORDER (farther =
  worse) but numbers ~2-3 pushes too high vs the brute-force truth (4.3 vs 2 at d = 0.05; 7.6 vs 5
  at 0.7): it values "best of 8 random pushes", not the best push. A deep narrow pit at the goal
  (0.6 -> 4.3 within 0.05) is what rewards an exact stop. The planner only needs the order.
  *(MILESTONE-1 2.3-2.4)* — likely (one seed)
- **TD without an "arrived" judgement can't learn from own episodes**: hovering near the goal
  is taught ~5-6 pushes, the critic's well becomes a spike (0.02 from the goal already looks
  far), the agent collapses (99.5 -> 32%). Harmless on random walks (they rarely hover), fatal on
  the agent's own data. Cause = how the data is built: the only "0" is the exact rested end
  moment. Fix options (what counts as 0; which goal an episode is paired with) — open, carried
  to the maze. *(E28, E29)* — settled (cause); fix — open
- **With the TD critic, the world model learning from own episodes removes almost all remaining
  wall pins** (4.3 -> 0.6%), as the learner predicted. *(E29 A)* — settled

### C. Wall pins (the remaining failure)
- Touching a wall is normal (71% of successes do); staying is the failure. The agent keeps
  pushing INTO the wall. *(E17)* — settled
- The critic is honest at the wall for still states (pressing is rated worse). *(E18)* — settled
- **The planner exploits imagination errors:** random plans are flattered by ~0.1 push/step,
  the plan CEM picks by ~1 push/step (model exploitation, Goodhart). *(E20, E21)* — settled
- Imagined states look real (no "gaps"); they are plausible but wrong. *(E20, E22)* — settled
- The learned imagination causes ~half the wall pins; the other half remains with perfect
  imagination (critic or search). *(E19, E25)* — settled
- 10-step chain training halves drift but doesn't reduce pins; an ensemble penalty adds
  nothing (it only stabilizes seeds). *(E23, E23a, E24)* — settled for these two fixes
- **Training the world model on the agent's OWN episodes removes the imagination's share**:
  wall-goal pins 11.4 -> 4.0%, equal to the perfect-imagination floor; flattery on the wall
  0.92 -> 0.55; a control with the same amount of random data does not. Chains and ensembles
  failed because they improved the model on the wrong (random) states. *(E26)* — settled
- The last ~4% of wall goals: critic or search; the critic still learns from random walks only.
  *(E25, E26)* — open
- **Hindsight labels j - i break on the agent's own episodes**: the planner arrives in ~4 pushes
  and then stays, so j - i counts WAITING time ("19 pushes to go" while already there); the
  critic learns "at the goal = far" and the agent collapses (5% reached). Own-episode critic
  data needs "pushes to FIRST arrival": a threshold in pushes, or the step rule (TD). *(E27)* — settled
- "Reached but not still" was the critic not rewarding an exact stop (wobble), not the push
  budget: the TD critic closes most of it (gap 5.0 -> 2.0 points). *(E27 seed 0, E28)* — likely
- With the TD critic, LEARNED imagination already pins only 4.3% of wall goals, the level E25 needed
  TRUE imagination for. So the imagination's "share" of pins depended on the critic too. *(E28)* — likely

### D. Refuted (kept so I don't re-believe them)
- "The predictor is worse at walls" *(E14, withdrawn by E15)*
- "The map squeezes the wall strip so the critic can't see the gap" *(E17 guess, E18)*
- "Imagination drifts into gaps of the map" *(E20, E22)*
- "Resolution causes the pins" *(E16)*

### E. Two-Room (E30-E45; full story in docs/milestones/MILESTONE-2.md Part 2-3)
- **The world model was under-trained for 40 experiments**: 3k -> 12k JEPA steps took 77 ->
  90.6% (E41); 48k: 93.7% reached, 91.9% success, 5 seeds x 200 tasks (E42). — settled
- **The near-goal misses came from the predictor, not the critic** (swap test, E40), after four
  experiments (E36-E39) chased the critic. — settled
- **The world model is no longer the limit at 48k**: a critic on the TRUE state with true
  physics reaches 90.4% (E44); play improves wall imagination (-27%) but not success (E45). — settled
- **Remaining failures**: hairline misses at wall goals ("free stillness" meets a sharp success
  line, E44) and 1% systematic misses where the planner trusts plans imagined through the inner
  wall (MILESTONE-2 3.4). — settled (anatomy); fix — open
- **Transfer from the point mass** (E30): confounded so far (steps not matched). — open

### F. Push-T (E46-E49, bring-up; docs/experiments/PUSH-T.md)
- **A move input to the encoder lets it skip the images**: z = g(previous move), prediction
  trivial, held-out error tiny (E46). Fix: encode one frame, give the predictor the history. — settled
- **Training from scratch needs GroupNorm + SiLU** (ReLU units died, up to 100% per layer, E46). — settled
- **The bring-up world model encodes the pusher (R^2 0.98) and the T position (0.82), but not
  the T angle**, at any level of the encoder, through 30k steps; the same CNN learns the angle
  supervised (R^2 0.97). So: not capacity, the objective gives no reason (bring-up). — settled
- **Not fixed by**: SIGReg weight 0.1 / 10, 90% contact data (E47); D 192 with LeWM's projector
  (E48); frameskip 5, 5x data (E49). All three together even lost the T position (E49). — settled
- **An MLP on TRUE states learns contact dynamics only slowly** (100k steps: 10-move T error 27
  u vs 51 for "T stays"; worse than "T stays" at 20k) (E47). — likely (one seed)
- **No model plans**: 0-6% success, 2-16% T only, 50 tasks, LeWM's protocol (E48, E49). — settled
- **Correction 2026-11-30 to the next line:** its split leaked (185 demonstrations x 101 replays).
  Split by demonstration: linear angle R^2 on z 0.875, on the 21 unseen val demos 0.890 (CLS 0.940,
  0.949); random weights about 0. Still encoded, also on unseen demos; z just misses the 0.9 line.
- **LeWM's released latent encodes the T angle; training put it there**: linear probe on z
  R^2 0.914 (CLS 0.961; MLP 1.9 deg median error) on held-out episodes; random weights 0.11
  (E50 part 2). So a JEPA + SIGReg CAN learn it: the gap is in our setup. Caveat: frames from
  its training episodes. — settled
- **Correction 2026-11-30 to the next line:** 87.6% is 8.4 points under the paper's 96%, so E50's own
  target (within a few points) was missed: it runs and plans well, but is NOT reproduced.
- **LeWM's released Push-T model reproduces on the M1**: 87.6% (5 seeds: 82-92), their code and
  protocol, 4 min per 50 tasks (E50 part 1). So a working reference runs locally. — settled
- **LeWM on unseen demonstrations: 81.9% vs 88.1% on seen ones; gap 6.2 points, 95% interval -0.3 to
  13.2 = inconclusive** (21 + 21 demos, 3 seeds, E50 part 3). It plans on unseen data; whether the seen score is
  inflated is undecided, and more tasks would not settle it cheaply. — open
- **The training data is not why our latent lacks the T angle**: our unchanged model on LeWM's frames (expert motion,
  their rendering with the green goal T, 30k moves) reaches angle R^2 0.018 at 20k steps (guessing level), like our own data
  (-0.02) (E52). Our data even turns the T more (136 vs 40 deg per 50 moves). — settled (one seed, this scale)
- **LeWM's SIGReg is about 12x ours, and at that strength our latent starts to encode the angle**: LeWM multiplies the
  statistic by the batch size, so weight 0.09 at batch 128 acts like our lam about 12 (E48's lam 0.1 was ~120x weaker).
  E48's model with LeWM's SIGReg: angle R^2 0.36 at 20k steps and still rising (controls about 0), z uses 72 of 192 dims
  (LeWM 61, E48 5.5); pusher R^2 drops to 0.77 (E53 item 7). Continued to 40k: angle R^2 0.657 (median error 17 deg, constant
  guess 81), still rising slowly. Same-probe check: pusher MLP R^2 0.99 -> 0.86 vs E48, T position 0.88 -> 0.96, angle MLP
  0.85 (E53 item 9). Planning still fails: 0% success, T only 6% (E53 item 9). To 80k: the angle levels off at 0.77 linear / 0.88 MLP, the pusher
  does not recover (MLP 0.83); a learning-rate drop gives no jump (+0.008 in 5k; a slow gain not ruled out) (E53 item 10). — supported (one seed); open: the pusher cost,
  the rest of the gap to 0.875, why planning does not improve
- **Our latent is about 4x less precise than LeWM's, though 64 px is not a hard limit**: same probe recipe, median errors:
  T position 28 vs 6-7 u, angle 8.9 vs 2.2 deg (ours E53 80k vs LeWM released; tolerance 20 u). E48 reads the pusher to 3.6 u
  (under half a pixel), so our CNN is precise about what training rewards (E53 item 11). The predictor adds 1.9x on top for
  moved-T cases, not specific to the planner (item 10). Planning: 2%. — supported (probe errors are upper bounds; test data differ)
- **Neither frameskip 5 nor a longer low learning rate closes the precision gap**: frameskip 5 at LeWM's strength is worse
  on every readout at 40k (T 39 vs 28 u, angle 18 vs 10 deg, pusher 53 vs 39 u); 20k more steps at lr 3e-5 add +0.006 angle R^2
  and leave the T at 28 u (E53 item 12). Planning stays at 0-2%. — supported (one seed each)
- **Our planning is far off, not nearly right**: at the closest moment of each run, the median position error is 126 u and
  the angle 23 deg (LeWM 17 u, 2 deg; tolerance 20 u, 20 deg); difficulty-matched, LeWM succeeds 85% and we 0%. The 64 px
  margin is not the binding limit yet. The bring-up (no angle) gets closer than E53 (D 3.3 vs 6.3) (E53 item 13). — settled
- **LeWM's predictor, trained with our optimiser (Adam 3e-4), does not bring the angle in**: angle 29 deg, T 35 u at 40k
  vs 10 deg, 28 u with our predictor; linear angle R2 about 0 throughout (E53 item 14). Not yet tested with LeWM's own
  optimiser (AdamW 5e-5, warm-up). — supported (one seed)
- **The latent cost orders far states (D 5-15) poorly for everyone**: rank correlation with the true distance, per goal,
  E53 0.06, LeWM 0.11, bring-up 0.36. Near the goal (D 2-5) LeWM 0.47, E53 0.29, bring-up 0.58. LeWM's success does not
  come from long-range cost ordering (E53 item 15). — supported (one checkpoint each)
- **Our predictor is the main reason our planner is far off**: with the simulator's futures, our own latent cost (E53
  100k) gets as close as the true distance does (closest D median 1.40 vs 1.53; our planner 7.93). The search also
  loses the last step: with perfect futures and cost it succeeds 35%, then drifts away (end-state-only scoring is the
  untested suspect) (E53 item 16, 20 tasks). — supported
- **Our predictor barely imagines the T being pushed**: its imagined T error follows the "nothing moves" guess (100 vs
  117 u at 25 moves; real frame 20 u), and its plan ranking matches true futures poorly already at 5 moves (rho 0.35)
  (E53 item 17). — supported (one checkpoint)
- **Our planner matches LeWM's except in move size** (LeWM 21 u per move, ours 72 u); with true futures and cost, LeWM's
  move size stops the drift (end D 2.4 vs 5.0) but not the failures (40% vs 35%) (E53 item 19). Why S-true fails 60% of
  our tasks is open: our tasks or a bug. — supported (20 tasks)
- **Our planner with TRUE physics loses to LeWM's planner with its learned model on LeWM's own tasks**: 30% vs 70% on
  the same 20 tasks (10 LeWM-only wins, 2 ours-only). Our simulator reproduces LeWM's recorded runs (T 0.3 u median), so
  the fault is in our planning loop or its score (E53 item 20). — supported (20 tasks)
- **Our planning loop is broken, not the score or the simulator**: LeWM's own CEMSolver with our simulator and D reaches
  90% (18/20) on the tasks where our loop reaches 30%. All our planning numbers (items 13-20, and the 0-2% with our
  models) ran on our loop and are understated (E53 item 21). — settled (the gap is far beyond 20-task noise)
- **With LeWM's planner and cost, our models reach 10-30% where LeWM's reach 70%** (same 20 LeWM tasks; oracle 90%):
  E53 100k 10%, bring-up 30%; neither wins a task LeWM loses. The gap is now our encoder + predictor (E53 item 22).
  — supported (20 tasks)
- **LeWM's predictor design does not close our gap**: jointly trained with our CNN encoder, it plans at 10% (our Adam)
  and 0% (LeWM's optimiser, 40k steps) in LeWM's planner, vs 10% with our predictor; probes are worse too (angle 29 /
  53 deg vs 10) (E53 items 14, 18, 23). The remaining suspect is the encoder or the whole recipe. — supported (one seed)
- **The predictor is the planning bottleneck, not the encoder**: with true futures in LeWM's planner, our 64 px E53-setting
  encoder (20k) plans at 90%, the same as the true distance; with our predictor the same encoder plans at 5% (E53 item
  28). — supported (20 tasks, one seed; the gap is far beyond 20-task noise)
- **224 px frames make a much more precise encoder** (angle 3.7 vs 12.7 deg, pusher 20 vs 36 u, T 17 vs 29 u at 20k; the
  angle appears by 4k), but this does not reach planning while the predictor fails (full arm 5% vs 5% at 40k) (E53
  items 28, 30). — supported (one seed)
- **The encoder-only planning test discriminates**: an untrained encoder steers in ~1/15 tasks where the trained one
  steers in 18/20 (E53 item 30). — supported
- **Our HistPredictor ignores the moves** (prediction error with zero moves = with real moves, 2.07 vs 2.12); **LeWM's
  predictor, trained with our encoder, uses them** (12 vs 151 at 224 px) (E53 items 30-31). — supported
- **With LeWM's predictor recipe our encoder keeps the pusher and loses the T** (angle never appears; T 39-41 u at 100k)
  and planning stays at 10% (best 30% at 224 px, 25k, then falling as training goes on) (E53 item 31). The recipe was
  copied except the move z-scoring and the pixel normalisation, and the data is exploration, not expert. — supported (one seed)
- **Our data path and loop can teach our MLP predictor the moves**: on the true state it predicts the next pusher position
  to 1.2 u with the real moves vs 19.5 u with zero moves (E53 item 32). The failure is in the jointly learned latent.
  — supported
- **How the moves enter our MLP predictor is not the bottleneck**: z-scored + embedded moves (LeWM's action encoder) give
  real/zero error 0.89 vs 0.99 and planning 10% vs 10% at 40k; the encoder learns the same (E53 item 33). — supported (one seed)
- **Lead: the predictor uses the moves only when the latent holds the pusher.** Bring-up: pusher 9.6 u, real/zero 0.046,
  planning 30%; every E53-setting checkpoint: pusher 40-67 u (worsening with training), real/zero 0.89-1.08, planning 5-10%;
  LeWM-recipe encoder: pusher 16-20 u, moves used (items 31, 33, 34). Rule verdict inconclusive (rho 0.595 vs 0.6); one
  precise-pusher point, confounded (D, head, SIGReg strength). — open, consistent so far
- **LeWM's failures: the planner imagines reaching the goal equally well in failed and successful runs (sqrt J 1.4 vs 1.3);
  reality differs (latent error 9.0 vs 3.4 at block 5), and not on the recorded moves of the same tasks (2.5 in both)**.
  Suspect: the predictor on planner-chosen moves, above all during contact; encoder and cost are not flagged. Not
  proven: a swap is needed (E51 stage 0). — open
- **LeWM's and DINO-WM's Push-T training data are the same rows** (all 2,336,736 checked; images only on
  2 episodes); 185 demonstrations x 101 replays (E50). — settled
- **Our planning evaluation is not exactly LeWM's** (found reading their code, 2026-11-25,
  docs/explainers/LEWM.md): they execute all 25 planned moves before replanning (2 plans per
  episode; we execute 5) and draw tasks from their TRAINING episodes (we use held-out
  exploration). Irrelevant at 0-6% success, but must match before any comparison. — settled
- **Purposeful rotation in the data is untested**: the "turning" explorer did not turn the T
  more (3.7 vs 3.5 degrees per moved step) (E49). — open

## 2. Mental models I trust

1. **A learned model is a measure; a search turns it into a target.** Whatever the model gets
   wrong in a flattering direction, the optimizer will find (E21). Check fixes on the inputs
   the SEARCH picks, not on random ones.
2. **Perfect knowledge + wrong cost loses to imperfect knowledge + honest cost** (E10).
3. **A loss gives you what it asks for, nothing more.** Prediction loss -> predictable map,
   not a distance map (E6). Collapse is what "predict well" alone asks for (E2).
4. **States can be sampled, causes can't** (my note on H-JEPA): a summary of a stretch of time
   may drop states, but must keep every action, or the change is unexplained.
5. **A cost learned from inside can't catch its own mistakes**: an outside signal (human,
   sensor, world) must say no. Fixed root + learned layer. (IDEAS, 2026-11-05)
6. **Train where you are used.** A model is only checked where its data came from; a planner
   goes elsewhere. Learning from your own episodes fixes the model where it matters, which
   better training on the old data cannot (E26 vs E23a, E24). This is the loop the real arm needs.
   **Pull, not push:** don't try to cover every state in advance (no day-one god agent);
   learn on demand from what the tasks you actually get expose, like pull production in a
   supply chain. The loop never ends: new tasks -> new states -> new errors -> new rounds.

## 3. Open questions (most important first)

1. **Why does our latent miss the T angle when LeWM's has it?** Data ruled out (E52). SIGReg strength found as a
   lead: at LeWM's real strength, angle R^2 0.36 at 20k and rising (E53 item 7). Open: does it reach LeWM's 0.875 with
   longer training, and what closes the rest (predictor, encoder, length)? — open, next
2. **Temporal prediction and static attributes**: is a feature that rarely changes encoded only
   where it changes what happens next? (PLAYBOOK 4.6) — open
3. **The search exploits imagination errors at contact** (Two-Room wall misses; Push-T will
   test it harder). Candidates: contact data, model uncertainty (ensembles), a cost that
   distrusts rarely-seen regions. — open
4. **The critic from own episodes** collapses (E29, E35: hover moments). — open
5. **"Free stillness" at walls**: a cost that tells "held still" from "came to rest" (matters
   where contact is common). — open
6. **Hierarchy**: what does it add on top of an honest critic? Needs a world where flat planning
   fails. — open
7. **Learning from failure without a list of failures**: surprise, TD error, own "not arrived"
   judgement, predictor disagreement as signals; then practise there on purpose. — open (2026-11-18)
8. **Transfer**: newborn vs fine-tuned, measured as data saved; which knowledge transfers to
   Push-T and the SO-101 (vision, self-motion) and which doesn't (objects, contact). — open
9. **My hypothesis**: in a new task, most failure comes from the cost (what counts as good),
   less from a generally trained world model (E10/E11, E26). Push-T so far fails at the world
   model (E48-E49). — open
10. **Language goals**: E(instruction, z) as the E13 critic with a text goal (IDEAS). — idea
11. Why did 2 of 5 chain-10 seeds break (E23a)? — parked

## 4. Glossary

- **z**: the 16 numbers the encoder makes from a picture. **Map**: how z is laid out.
- **Imagination**: the predictor rolling z forward under planned pushes.
- **Critic / TC**: network estimating pushes still to go. **IC**: fixed 0/1 "arrived" cost.
- **Pin / pinned**: episode ends with the dot pressed on a wall, goal not reached.
- **Oracle / true imagination**: planning with the world's real physics (diagnostic only).
- **Hindsight label**: a still moment j of a recorded walk becomes a goal; label = j - i pushes.
- **e_k**: chained k-step prediction error divided by the mean variance of z (Push-T).
- **Probe**: a small model (linear or MLP) reading a true quantity from z on held-out frames; R^2.
- **T only success**: the T within 20 u and 20 degrees of its goal, pusher anywhere.
