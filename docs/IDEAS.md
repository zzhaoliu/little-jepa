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

## Cost: thresholds and who makes the cost honest (2026-11-05)

- Goals in real use (SO-101 "pass a cup") are NOT joint angles; they arrive as a latent from
  some goal module (language, gesture, image). So arrival must be judged in latent space.
  LeCun's AMI paper (p. 38) agrees: task costs live in the TRAINABLE part, e.g. a network
  trained to measure "is the nut set on the screw?". The immutable IC is for drives and
  safety guardrails. His team's robot papers (DINO-WM, V-JEPA 2-AC) just use latent distance
  to a goal image, no threshold, no critic = our E10.
- Thresholds: a hindsight label needs NO threshold. Take moment j of a recorded walk as the
  goal; it was reached exactly at j. Label for an earlier moment i = j - i pushes. The
  threshold moves to STOPPING, and there it can be in pushes ("critic < 1 push left"),
  which means the same in every world. Latent units (our 0.6-0.7) mean nothing elsewhere.
  Catch: j - i from random walks counts detours (an upper bound), so lean to the minimum
  (asymmetric loss now, Q-step rule later).
- Should cost be learned dynamically? An agent can't find out "I satisfied the cost but
  missed the intent" by asking that same cost. A signal from outside must say no (a human,
  a sensor, the world). So: a FIXED root (drives, guardrails, human judgment; immutable, or
  the agent makes it trivially easy) + a LEARNED layer (task cost, critic) corrected when the
  outside signal disagrees. Names: inverse reward design (the designed cost is evidence of
  intent, not the intent), RLHF reward models. Same as the core question: who makes the
  COST honest?
- After the cost: hierarchy (HWM 2026, H-JEPA 2026 in papers/). It fixes the same failure
  (cost not decreasing along the real path) a different way: each level only plans a short
  jump to a latent subgoal. Question: in our world, does a good critic make hierarchy
  unnecessary, or do both help?
- Why did LeCun's team push hierarchy first? (Claude's reading of the papers, not their words.)
  Latent distance already works on short greedy tasks; failures show on long / non-greedy
  ones, which hierarchy targets. Hierarchy IS the AMI program (H-JEPA, 2022) and needs no
  task rewards. It also cuts planning compute (3x in HWM). They work on cost/map too.
  My gut: hierarchy may be the more impactful line. Claude's note: not rivals. H-JEPA's
  higher levels drop fast detail and keep slow task state, i.e. a map where distance is
  more honest. Hierarchy is partly a map fix; the top level still needs an honest cost.
  Plan: cost first (focus), then hierarchy, and ask what hierarchy adds on top.
- Goals from instructions: "Proving and Improving the Platonic Representation Hypothesis
  with JEPAs" (Balestriero & LeCun, Oct 2026; only press coverage read so far). Claim:
  JEPAs trained on different modalities converge to the same representation up to a
  rotation, given "good views". If true, a text-JEPA could say the goal and one rotation
  maps it into the vision latent space = a concrete path for the BIG item below. It says
  how z_goal ARRIVES, not whether the cost toward it is honest.
- To read: "Value-guided action planning with JEPA world models" (Destrade, ..., LeCun,
  arXiv 2601.00844): shape the map so latent distance ~ value, instead of a separate critic.
  AdaJEPA (2606.32026): the world model adapts during MPC (my "fix its own map" idea?).

## Model exploitation (found 2026-11-06, E14-E21): a lesson to keep

- Wall pins were not the map, the critic, the data amount or the pixel count. The PLANNER
  exploited small errors of the learned 10-push imagination: random plans are flattered by
  ~0.1 push per step, the plan CEM picks by ~1 per step (E20, E21). Any optimizer that
  searches a learned model will find where the model is wrong in its favour.
- CAVEAT (2026-11-06, E23a/E24): two imagination fixes (10-step chain: drift halved;
  ensemble) left the same ~4-5% pin floor. E19 tested rescue from a pinned state, not
  avoiding the pin. Exploitation is real (E21), but may not be what CAUSES most pins.
  RESOLVED (2026-11-07, E25): full episodes with true imagination halve wall pins (11 -> 5%
  of wall goals, 5/5 seeds) and raise reached 81 -> 94%. So the learned imagination causes
  about half; the rest remains with perfect imagination (critic or search). Open: what the
  true imagination gets right that chains and ensembles did not supply (wall contact?).
- Names: model exploitation (model-based RL); optimizer's curse; the general law is
  Goodhart's law: "when a measure becomes a target, it stops being a good measure". The
  imagined critic score is the measure; the search makes it the target.
- So it is general, not about walls. Walls are just where a wrong plan costs the most
  (a push into the wall is free to imagine and does nothing).
- General defences: a better multi-step imagination (train on chains); a planner that
  distrusts imagination where it is unsure (several predictors, penalize disagreement);
  a gentler search. To understand more deeply: why do errors exist at all where the search
  looks (the search goes where training data was thin?), and how do brains avoid it
  (acting and checking: replanning every step is already a partial defence).

- PARKED (2026-11-06, E23a): 10-step chain training broke 2 of 5 seeds (reached 13.5% and
  9.5%, many far misses) while halving the drift. Candidate causes, unchecked: unstable
  training through 10 own-output steps; fewer distinct records (7.5k vs 30k, same frames);
  the critic built on that map. Look first (z_spread, probe R^2, critic at the goal) if
  chains come back, e.g. per level in hierarchy.

## From the so101-hardware session (2026-11-11): read before designing hierarchy

`~/Projects/so101-hardware/RESEARCH-NOTES.md`, R1-R5. All hypotheses unless marked measured.
- R1: H-JEPA's upper levels lose information on purpose (sample states every s steps,
  compress); the latent ACTION must cover all s steps ("states can be sampled, causes can't").
  Hierarchy is temporal only; spatial/object abstraction is not explicit.
- R2: no H-JEPA follow-up yet on real robots / action-free / language. Reading rule: does a
  paper PLAN with the model, or IMITATE demonstrations?
- R3: slow-feature collapse: with many scenes that are constant within an episode, a
  scene-only z passes prediction AND marginal SIGReg. Not our risk in one point-mass world;
  a real risk on diverse SO-101 data. Alarm: linear probe z -> joint angles.
- R4: deployment challenges table. Our evidence on its #4 ("planner exploits model errors ->
  ensemble penalty"): E24 measured the ensemble penalty adds NOTHING to pins here (beta 1 =
  beta 0); it only stabilized seeds. E25: imagination causes ~half the wall pins.
- R5: instruction -> goal as a learned energy over z_top (a goal = a SET of states), trained
  by hindsight relabeling + contrast, shaped by steps-to-go. Our E13 critic is the measured,
  single-modality version of the "shaped by steps-to-go" part (79 -> 88.5%).

## Instruction -> goal energy E(s, z) (asked 2026-11-11; after hierarchy)

- Meaning, defined operationally: two instructions mean the same iff the same world states
  satisfy them (given the situation). The invariant is a SET of states, not a sentence.
- E(s, z_goal | z_now) = steps-to-go from z_now into G(s). This is our E13 critic with the goal
  picture swapped for a goal encoder h(s); h is one encoder per channel (text, audio, gesture,
  picture), all into the same space.
- Training (yes, it must be learned: word -> concept is a convention): hindsight relabeling.
  Walk, then DESCRIBE the state reached at j in any channel or wording; label = j - i.
  Paraphrases attached to the same end states get the same labels, so they are pushed to the
  same ENERGY. That is the invariance we need: functional (same E), not identical vectors.
- The concept space is not a third world: it is z_top, learned from observation alone. Language
  is a pointer into it, learnable from few pairs because the concepts already exist.
- Not invariant on their own: indexicals ("my", "that", "me") need z_now. Intention
  ("I want my cup" -> fetch it) needs a model of the speaker. Unsaid constraints ("don't
  break it") come from the fixed IC, not from E.
- Toy test (later): point mass; synthetic instructions ("stop near the top wall", "top
  edge, at rest") plus goal pictures. Hold out paraphrases AND one channel; test whether E
  ranks states the same as for seen wordings.

## Critic by the step rule (TD / Q-learning), parked 2026-11-16

- Today's hindsight label j - i needs ONE walk that went all the way. Step rule:
  V(s) target = 1 + V(s'), one recorded step is enough; values chain backward ("stitching").
  Best-next-push version (Q-learning) gives the MINIMUM, not the walk's detours (E9's need).
- Fits LeCun: position paper p.15 trains the critic from short-term memory of perceived OR
  IMAGINED states, "similar to ... A2C". His objection is to MODEL-FREE RL (reward as the only
  teacher, real trials as the only data), not to TD for a small critic on a learned world model.
- Risks: errors propagate; "best next" is optimistic where data is thin (our exploitation again;
  pessimism fixes it, our asymmetric loss = IQL's expectile idea); long chains compound (HWM:
  GCIQL maze 85 -> 33% with horizon). Hierarchy shortens chains.
- When: after hierarchy, or when the critic must learn from the agent's own episodes.
  UPDATE (E27, 2026-11-16): that case came: own episodes loiter at the goal, so j - i labels
  count waiting time and break the critic. The step rule with the best next push gives a
  loitering state ~0 ("stay" is the best next push). Now the main reason to do it.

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

## Encoder: one frame + predictor history (LeWM) vs two frames + last push (ours) (2026-11-17)
- LeWM: z_t = enc(ONE frame); the predictor (causal transformer) reads the last N z's + action
  blocks (N = 3 for Push-T/Cube, N = 1 for Two-Room) and must work velocity out from them.
  Its own probe: joint velocity in z is nearly absent on Cube (linear r = 0.095 vs DINO-WM 0.763).
- Ours: z alone is the full state (position + velocity), so the goal and the critic can say
  "still" and a one-step MLP predictor suffices. Cost: each frame is encoded twice.
- Brain: fast motion is sensed EARLY (direction-selective cells, area MT; damage there gives
  "frozen snapshot" vision), i.e. a two-moment comparison, like our encoder; the efference copy
  of one's own command is like our "last push" input. Slower context lives in working memory,
  like LeWM's history.
- Open: if we switch, "still" must come from a WINDOW of z's in the goal and the critic.
  Try only when a world needs more than one push of history.

## Active perception: looking to know, not to change the world (2026-11-22, learner + Claude)
- The learner's observation: when information needed for success is missing, we act to get it
  (eye and neck movements, touch, attending to a sense, moving closer). These actions change
  what we KNOW, not (normally) the world. "A function any task can call" is a useful metaphor
  for explaining this, NOT the mechanism: there is no separate looking module. The mechanism is
  ordinary planning, over a state that includes the agent's knowledge.
- What the mechanism needs, in our architecture:
  1. Memory (a belief state): a latent that combines views over time (recurrent, state-space,
     or attention over past frames). Without it a glance is forgotten at once.
  2. The sensor's pose in the state and its moves in the action (pan, tilt): the predictor
     learns "if I look there, I will see this", so a look's outcome can be imagined.
  3. A planning objective under which knowing pays off. Either implicitly (a critic on belief
     states learns that looking first reaches goals in fewer moves) or explicitly (the
     planner's score rewards reduced uncertainty, e.g. ensemble disagreement, as in curiosity).
     Looking emerges from the same planning loop when uncertainty blocks success.
  - It needs the agent to estimate its own uncertainty honestly.
  - Costs decide the means: a glance is almost free, walking over to look is not.
- Division of labour: the encoder turns one view into a representation (unchanged); memory
  accumulates knowledge; the planner chooses where to look because looking is an action with
  a cost and an expected value.
- First test bed: Push-T through a movable window (table larger than the view: find the T, keep
  it in view, check the goal area). Real counterpart: a wrist camera on the SO-101.

- **Plan for the world that will exist when the action lands** (learner, 2026-11-22). Real
  compute takes time; the world keeps moving. Add one action of delay in the simulator, and let
  the agent imagine one step ahead with the committed action before planning. Details:
  docs/WORLD-PUSH-T.md section 12.5.

