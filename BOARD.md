# Board: what I know, in one page

Read this first after time away. EXPERIMENTS.md is the full log (evidence); IDEAS.md is the
parking lot (not yet decided). This board holds only what is DECIDED or CONCLUDED, one line
each, with the experiments behind it. Updated after every experiment or decision.

Status words: **settled** (solid evidence, would need strong new evidence to change),
**likely** (good evidence, one gap), **open** (question still live), **refuted** (was wrong).

---

## 1. Where I am (2026-11-16)

- **Agent today:** pixels -> JEPA world model -> CEM planner scoring with a hindsight critic,
  and the world model retrained on its OWN episodes (2-3 rounds). Reaches **95%** of 200 tasks
  (32x32, 5 seeds, ±1.6). Wall goals 93%, centre 96.5%. (Without own episodes: ~90%.)
- **Remaining failure:** wall pins ~4% of wall goals (1.4% of all tasks) = the floor even with
  perfect imagination (E25). It belongs to the critic or the search.
- **Next:** decide (after E27's design flaw): close the pin question and go to hierarchy, or
  first give the critic the step rule (TD), which E27 showed is needed to learn from own
  episodes. Guided reading runs in its own session (`reading/PLAN.md`).

## 2. The agent, part by part

| Part | What it is now | Why this way | Status |
|---|---|---|---|
| World | 2D point mass with friction and walls, 32x32 pixels, pushes held 5 ticks | simplest world with walls and inertia | settled |
| Encoder | MLP: 2 frames + previous push -> z (16 numbers) | one frame can't show velocity (E1 probe: vx .94, vy .88) | settled |
| Predictor | MLP: (z, push) -> next z, trained one step at a time | chains and ensembles didn't help pins (E23a, E24) | settled for now |
| World-model data | 30k random records + the agent's own episodes, 2-3 rounds of play -> retrain | own states cut wall pins 11 -> 4%; same amount of random data doesn't (E26) | settled |
| Training loss | prediction MSE + λ·SIGReg, λ = 1, 64 directions | λ=0 collapses, λ=10 loses position (E1) | settled |
| Cost | hindsight critic on (z, z_goal): "pushes until there and still", asymmetric loss | beats latent distance 79 -> 88.5%, far misses -> 0 (E13) | settled |
| Planner | CEM, 10-push horizon, 300 samples, 5 rounds, start std 0.5, replan every push | start std 0.5 took the oracle 13 -> 16/20; more search didn't help (E4) | settled |
| Stopping | none: every episode uses 40 pushes | self-stop needs its own threshold; removing it changed nothing (E13) | decided |
| Goal | a picture of "there AND still" | my decision: no compromise on stillness | decided |

## 3. Conclusions, grouped by the problem they answer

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
- "Reached but not still" is the planner/critic not settling (wobble), not the push budget.
  *(E27, seed 0 only; E11 oracle had the same gap with true state)* — likely

### D. Refuted (kept so I don't re-believe them)
- "The predictor is worse at walls" *(E14, withdrawn by E15)*
- "The map squeezes the wall strip so the critic can't see the gap" *(E17 guess, E18)*
- "Imagination drifts into gaps of the map" *(E20, E22)*
- "Resolution causes the pins" *(E16)*

## 4. Mental models I trust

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

## 5. How I work (method rules, from EXPERIMENTS.md)

1. 200 tasks and 5 seeds for any comparison. 2. One change at a time. 3. Test where the failure
happens, including who picks the inputs. 4. Every diagnosis needs a control. 5. Thresholds in
meaningful units. 6. Set the drop rule BEFORE running. 7. Stop a rabbit hole when I can name the
mechanism and a general fix direction. 8. Stay at 32x32; bigger settings only to verify something.

## 6. Open questions (most important first)

1. Hierarchy: in our world, what does it add on top of an honest critic? Needs a world where
   flat planning fails (maze?). — open, next
2. The last ~4% wall-goal pins: does the critic learning from own episodes remove them, or is it the search? — open
3. ~~What true imagination gets right that chains/ensembles don't~~ — answered by E26: the
   planner's own states.
4. Why did 2 of 5 chain-10 seeds break? — parked
5. Language goals: E(instruction, z) as the E13 critic with a text goal. — idea, after hierarchy

## 7. Glossary

- **z**: the 16 numbers the encoder makes from a picture. **Map**: how z is laid out.
- **Imagination**: the predictor rolling z forward under planned pushes.
- **Critic / TC**: network estimating pushes still to go. **IC**: fixed 0/1 "arrived" cost.
- **Pin / pinned**: episode ends with the dot pressed on a wall, goal not reached.
- **Oracle / true imagination**: planning with the world's real physics (diagnostic only).
- **Hindsight label**: a still moment j of a recorded walk becomes a goal; label = j - i pushes.
