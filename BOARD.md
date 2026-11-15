# Board: what I know, in one page

Read this first after time away. EXPERIMENTS.md is the full log (evidence); IDEAS.md is the
parking lot (not yet decided). This board holds only what is DECIDED or CONCLUDED, one line
each, with the experiments behind it. Updated after every experiment or decision.

Status words: **settled** (solid evidence, would need strong new evidence to change),
**likely** (good evidence, one gap), **open** (question still live), **refuted** (was wrong).

---

## 1. Where I am (2026-11-15)

- **Agent today:** pixels -> JEPA world model -> CEM planner scoring with a hindsight critic.
  Reaches **~89%** of 200 tasks (32x32, 5 seeds). Wall goals ~82%, centre ~93%.
- **Biggest remaining failure:** wall pins, ~5% of all tasks (~11% of wall goals). Half come
  from the learned imagination, half remain even with perfect imagination (E25).
- **Paused on purpose:** the pin hunt (stopping rule reached: mechanism named, fix direction known).
- **Next:** hierarchy, after guided reading (separate session, `reading/PLAN.md`). Then maybe
  language goals (IDEAS.md).

## 2. The agent, part by part

| Part | What it is now | Why this way | Status |
|---|---|---|---|
| World | 2D point mass with friction and walls, 32x32 pixels, pushes held 5 ticks | simplest world with walls and inertia | settled |
| Encoder | MLP: 2 frames + previous push -> z (16 numbers) | one frame can't show velocity (E1 probe: vx .94, vy .88) | settled |
| Predictor | MLP: (z, push) -> next z, trained one step at a time | chains and ensembles didn't help pins (E23a, E24) | settled for now |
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
- More training makes the map's geometry worse; more data changes nothing. *(E8, E15)* — settled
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

## 5. How I work (method rules, from EXPERIMENTS.md)

1. 200 tasks and 5 seeds for any comparison. 2. One change at a time. 3. Test where the failure
happens, including who picks the inputs. 4. Every diagnosis needs a control. 5. Thresholds in
meaningful units. 6. Set the drop rule BEFORE running. 7. Stop a rabbit hole when I can name the
mechanism and a general fix direction. 8. Stay at 32x32; bigger settings only to verify something.

## 6. Open questions (most important first)

1. Hierarchy: in our world, what does it add on top of an honest critic? Needs a world where
   flat planning fails (maze?). — open, next
2. The other half of the pins (with perfect imagination): critic on MOVING states, or the search? — open
3. What does true imagination get right that chains and ensembles don't (wall contact?). — open
4. Why did 2 of 5 chain-10 seeds break? — parked
5. Language goals: E(instruction, z) as the E13 critic with a text goal. — idea, after hierarchy

## 7. Glossary

- **z**: the 16 numbers the encoder makes from a picture. **Map**: how z is laid out.
- **Imagination**: the predictor rolling z forward under planned pushes.
- **Critic / TC**: network estimating pushes still to go. **IC**: fixed 0/1 "arrived" cost.
- **Pin / pinned**: episode ends with the dot pressed on a wall, goal not reached.
- **Oracle / true imagination**: planning with the world's real physics (diagnostic only).
- **Hindsight label**: a still moment j of a recorded walk becomes a goal; label = j - i pushes.
