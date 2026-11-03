# Parking lot

## CORE QUESTION (2026-10-29): who makes the map honest?

Found: the learned latent map is folded (the two side walls are closer to each other than to
the middle; a ridge down the middle; a false valley at the opposite wall). The planner trusts
latent distance, so it drives to the wrong wall.

- JEPA's loss is PREDICTION. Nothing in training asks "latent distance = physical distance";
  any agreement is a by-product. So the map's geometry is not what behavior needs.
- "A concept arises when differentiating is possible AND necessary." For prediction,
  "near a wall" IS necessary (walls zero the velocity), so the encoder made it a strong
  concept, strong enough to pull opposite walls together. A simple world gives few
  concepts; maybe richer worlds force a finer, more useful map. Or maybe not: needs testing.
- My hypothesis: without manual tricks, the agent must FIX ITS OWN MAP from real feedback.
  Act, see what really happened, compare with what it imagined/believed, update. Self-
  evaluation. Like learning music or sport: aim in the mind, act, observe the world's
  answer, rewire until imagined and real agree.
- Pointers to read (Claude's suggestions, not yet checked by me): LeCun's AMI paper
  (trainable CRITIC in the cost module: "how far from done" is learned); hindsight
  relabeling (wherever I actually ended up becomes a goal I DID reach: free training
  data from failures); learning "steps-to-reach" (temporal distance) as the latent distance.
- Small test of the idea in this world: use the agent's own episodes to learn a
  steps-to-reach estimate, plan with it, see if the wall trap and false valley disappear.

- My hypothesis (2026-11-01), while reading Lecun's 2022 position paper and thinking about hierarchy
  planning:
  one-step training only ties NEIGHBOURING states together; nothing relates wall A to the opposite
  wall B, so the latent ball can "wrap" them close across a seam in latent space. H-JEPA could help:
  a high level with a long time scale plans macro steps (A -> middle -> B) and hands SUBGOALS down;
  lower levels only need to reach the nearby subgoal, so they never face the ridge.
  Hierarchy shortens the horizon each level must see;
  then the critic makes "latent space closer” reallt means "physical space closer".

  Claude's notes: (1) right about local vs global, but E7 shows one-step training does not
  FORCE the fold (clean bowls at step 430); it just doesn't prevent it. (2) LeCun's warning is
  about autoregressive GENERATION in pixel/token space; multi-step rollout training in
  LATENT space is something CEM already does at plan time, so training on it is arguably
  consistent, not contrary (check V-JEPA 2-AC's training loss). (3) Hierarchy shortens the
  horizon each level sees (helps cross the ridge), but the top level still needs a cost to
  choose subgoals; if its geometry is folded too, the problem moves up a level. So:
  hierarchy + an honest cost, not hierarchy instead of it.
  My correction (2026-11-04): H-JEPA does NOT mean RL-style waypoints. Its subgoals are
  latent targets produced by a higher-level, more abstract predictor/planner, not points
  picked on a graph of memories.

## Other

Questions and ideas that are NOT the current task. Write them here, then let go.

## From practice_notebook.ipynb

- Action limits (-1, 1): can a small push limit keep the agent stuck in a local minimum?
- Latent distance order != physical distance order: actions that look closer in latent
  space can move the dot further away. Fix by shaping the latent space, or by planning
  further ahead (until the goal is reached)?
- Is SIGReg's isotropic Gaussian a cause of the local-minimum problem, a fix for it, or neither?
- Why does the agent take curved routes (seen in 11_viewer) when a straight line exists?
- Can every latent point the planner imagines map back to a real, reachable state?
- Can the planner itself be trained (a neural planner) to find the shortest physical route?
- Resolution: if a step changes too few pixels, is the signal too weak for the encoder?
- Does the dataset need true states, or only frames? (needed for probes and scoring?)
- Data coverage: sample everything the world allows (corners!). But real worlds can't be
  fully covered: how does an agent notice "I was never trained on this" and retrain itself?
- Does an unbalanced training distribution hurt the world model?
- Self-improving loop: explore, test predictions, retrain when bad, repeat.

## Parked plans

- Milestones / pass-fail gates (drafted 2026-10-28, parked until the architecture is done):
  world shapes OK, probe R^2 >= 0.9 for x,y, multi-step prediction holds, 20/20 reached
  (score with true distance, stop with latent distance).
- numpy (world) vs torch (agent): should the world use torch too? Decision: don't
  decide now. Build it, see what breaks, then diagnose.
- Test later: without the previous action (2 frames only), do NEAR goals (precise stop) or FAR goals
  (compounding) suffer more? My guess: far. Claude's guess: near (replanning corrects far errors).
- Chains of pushes (T > 1) in training, so the predictor learns to imagine from its own
  guesses (jepa_worlds: 3-push chains were essential in the maze). Parked 2026-10-28:
  too much at once. Revisit if multi-step imagination drifts.
- Should frames/actions be standardised (mean 0, std 1) before the nets? Pixels are mostly
  ~0, actions span -1..1. Try later if training is unstable.
- Build intuition for knobs (D, SIGReg lambda, CEM samples, ...): small sweeps, one knob
  at a time, once the agent runs. Goal: diagnose a non-learning model myself.
- Large D + SIGReg: SIGReg forces ALL D dims to be filled (isotropic Gaussian). With only 4
  true numbers, what fills the extra dims? Pixel details? Does it hurt planning distance?
- Stop-grad AND SIGReg together? Not proven harmful. Costs: target branch stops teaching the
  encoder; SIGReg on z_target gives no gradient (my old gridworld bug); two collapse fixes at
  once make it hard to tell which one works. Possible experiment once (a) works.
- BIG: goals from instructions. Today a goal is a picture, but if I could already make the
  goal picture, I wouldn't need the agent. A real agent must turn ANY instruction
  (language, a pointed finger, a sketch) into a latent goal z_goal it can plan toward.
  (LeCun's AMI paper has a "configurator" + cost module for this; read when the
  picture-goal agent works.)
- WALL TRAP (found 2026-10-29 with the oracle): the goal says "still" (v = 0), cost charges
  velocity at every step, and the wall sets v = 0 for free -> CEM pins the dot against a
  wall near the goal. Oracle: full cost 16/20; position-only cost 20/20. The learned z can't
  drop velocity dims. Watch for it in the learned agent. Ideas: cost on position-ish part
  of z? weight early vs late steps? goal = position only (no "still")? softer walls?
- "cost at the final step only" scored 0/20 with MPC: goal always 10 steps away -> the
  planner procrastinates. Summing over steps makes arriving early pay.
