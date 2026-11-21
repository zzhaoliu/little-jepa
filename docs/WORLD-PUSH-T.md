# World 3: Push-T (draft spec, 2026-11-21)

Status: **draft for the learner's decisions** (section 9). Nothing built yet.

## 1. Why this world
1. One change from Two-Room: a second body the agent controls only through contact. The agent
   must move something it does not directly drive.
2. It goes straight at Two-Room's weak spot: imagination at contact (MILESTONE-2, Part 3.4).
3. It is a standard benchmark (Diffusion Policy, Chi et al. 2023; DINO-WM, Zhou et al. 2024),
   so our agent can be compared with published numbers.

## 2. The benchmark's physics, from its source code
Read from `gym_pusht/envs/pusht.py` (Hugging Face gym-pusht) and
`diffusion_policy/env/pusht/pusht_env.py` (Chi et al.); the two agree on everything below.

| item | value |
|---|---|
| engine | pymunk (Chipmunk 2D rigid bodies) |
| gravity | none (top-down table) |
| workspace | 512 x 512 px; walls are static segments (radius 2) at 5 and 506 |
| time | physics step 0.01 s; 10 physics steps per action; control at 10 Hz |
| agent | a circle of radius 15 px, **kinematic** (no mass; not pushed back by anything) |
| action | a TARGET POSITION for the agent, (x, y) in [0, 512] px |
| agent control | PD: acceleration = 100 x (target - position) + 20 x (0 - velocity), applied to the agent's velocity each physics step |
| T block | one rigid body, mass 1: a bar 120 x 30 px plus a stem 30 x 90 px |
| T on the floor | no floor friction model; space damping = 0 (see note A) |
| contact friction | set as `body.friction = 1` (see note B) |
| goal | fixed T pose: x 256, y 256, angle pi/4 |
| success | coverage = area(T at goal intersect T now) / area(T) > 0.95 |
| reward | min(coverage / 0.95, 1) |
| reset | agent at a random integer position in [50, 450); T at [100, 400), angle uniform in (-pi, pi) (gym-pusht) |
| observation | state (agent x, y, T x, y, angle), or 96 x 96 RGB pixels, or 8 T keypoints |

**Note A: the T stops the instant it is no longer pushed (to verify by running).** pymunk's
damping is the fraction of velocity a body KEEPS per second; 0 keeps none. Each physics step
multiplies velocity by 0^0.01 = 0. So the T never coasts: it moves only while the agent
pushes it (quasi-static pushing). This is my reading of pymunk's documented semantics.

**Note B: agent-T contact is probably frictionless (to verify).** In pymunk, friction belongs
to shapes, not bodies; shape friction defaults to 0. Setting `body.friction` likely does
nothing. If so, the agent can only push along the contact normal; it cannot drag the T
sideways by friction.

Also: both files compute the T's moment of inertia from the bar's vertices twice (the stem's
are not used), so its rotational inertia is slightly off. It is part of the benchmark as is.

## 3. How others evaluate on it

| | Diffusion Policy protocol | DINO-WM protocol |
|---|---|---|
| goal | the fixed goal pose (256, 256, pi/4) | a goal state reachable within 25 steps from a random start |
| goal given as | nothing (the policy is trained for that one goal) | a goal IMAGE |
| learning | imitation of ~200 human demonstrations | world model from 18,500 noisy replays of expert demos; planning with MPC + CEM |
| success | coverage > 0.95 | not stated in the paper (needs their code) |
| episodes | fixed set of seeds (not checked) | 50 start/goal pairs |
| results | DP is near the top of imitation methods (exact numbers not collected yet) | DINO-WM 0.90; IRIS 0.32; DreamerV3 0.30; TD-MPC2 0.00; gradient-descent planning 0.28, open-loop CEM 0.86 |

- **Our agent fits the DINO-WM protocol:** a world model plus a planner, reaching a goal
  image. That is the fair comparison.
- DINO-WM's data size matters a lot: 200 trajectories 0.08, 1,000 0.48, 5,000 0.72, 18,500
  0.92 success.
- DINO-WM uses frozen DINOv2 features at 224 x 224 and a 19M-parameter ViT predictor, on a GPU.
  Ours is far smaller. Matching 0.90 is not the aim at first; understanding where we stand is.

## 4. Our world (proposed)
1. **Physics: use the benchmark's own code, not a re-implementation.** Either wrap
   gym-pusht, or use pymunk with exactly its constants. A re-implementation of polygon
   contact in numpy would differ in small ways and break comparability.
   - Cost: pymunk steps one environment at a time, so data generation and true-physics swaps
     are slower than our numpy worlds. To be measured.
   - Setting the true state for swaps: gym-pusht's `reset_to_state` is documented to land
     slightly off the requested state. To be checked before any swap test.
2. **Action:** the benchmark's (a target position for the pusher, PD-controlled). Our CEM
   samples target positions instead of pushes.
3. **Observation:** frames of the 512 x 512 canvas, downscaled; 2 frames + the last action, as
   now. Resolution is a decision (section 9): at 32 x 32 the T's bar is under 2 px thick and its
   angle barely visible.
4. **"Still" comes free for the T** (note A). The free-stillness problem from Two-Room
   (MILESTONE-2, 3.2) does not exist for the block. For the pusher it is not an issue either:
   it is position-controlled.

## 5. The data problem (new in this world)
1. In Two-Room, random pushes covered the table. Here, **random target positions rarely touch
   the T**: the pusher wanders and the T sits still. A world model trained on that learns
   "the T never moves".
2. DINO-WM avoided it with noisy replays of expert demonstrations. We have no demonstrations,
   and want none (the agent should learn from its own experience).
3. Options, one to choose (section 9):
   - (a) random targets biased toward the T (e.g. a target near a random point of its
     outline, plus noise): about half the records involve contact, no demonstrations;
   - (b) random data, then play (the E32 loop): the agent's own attempts make the contact data.
     Probably too little contact in round 0 to start from;
   - (c) also train on the benchmark's public demonstrations: comparable with DINO-WM's data,
     but a departure from "learn from own experience".

## 6. What changes in the agent
- Encoder input grows (resolution, 2 shades or 2 colour channels for pusher and T). Likely the
  point where a CNN encoder and a GPU start to pay (MILESTONE-2, 5.3).
- The critic's "pushes to go" now means "actions until the T is at its goal pose". The rest
  recipe (goal = after 3 still moments) fits: the T is always still unless pushed.
- Success is about the T's pose, not the pusher's. With goal images, the pusher's position is in
  the goal picture too: DINO-WM requires "both agent and T" to match; the Diffusion Policy
  protocol ignores the agent. Decision in section 9.

## 7. A touch sense (the learner's question; a later one-change experiment)
- A virtual touch channel is easy here: pymunk reports contact points and impulses each
  physics step (the benchmark already counts contact points).
- Proposed later variant: add to the observation the contact force on the pusher (magnitude and
  direction, or just magnitude, like a single pressure pad). Compare with and without, one
  change.
- What it could fix: contact is what vision resolves worst (a 1-2 px gap at our resolutions),
  and imagination was worst at contact in Two-Room. Touch tells the world model directly
  "touching now, this hard", and lets the critic tell real contact from near-contact.
- What it can't fix: where the T is and how it is turned still come from vision.

## 8. Compute
- 96 x 96 frames are 9x the pixels of 32 x 32: about 9x the world-model training arithmetic with
  the current MLP encoder (about 2 h for 48k steps on one M1 core). A CNN encoder or a GPU
  becomes worth it here. The profile (`experiments/profile_compute.py`) gets rerun for this
  world.

## 9. Decisions for the learner
1. **Physics source:** wrap gym-pusht (most comparable), or pymunk with its constants in our
   own world class (fits our world interface; same physics). Either needs installing pymunk
   (and gym-pusht) from PyPI: your OK first.
2. **Resolution:** 96 x 96 (the benchmark's), or 64 x 64 (a compromise), with a CNN encoder?
3. **Data:** (a) biased random contact, (b) random + play, or (c) the public demonstrations.
4. **Goal and success:** DINO-WM style (goal images reachable within 25 steps; success = both
   pusher and T match, threshold from their code), the Diffusion Policy style (fixed goal T pose,
   coverage > 0.95), or both.
5. **Touch:** later, as a one-change experiment once the vision-only agent works (my
   suggestion), or from the start.

## 10. Not yet verified
- Note A (the T stops instantly) and note B (frictionless contact): run the code.
- Diffusion Policy's evaluation details (steps per episode, number of seeds) and its numbers.
- DINO-WM's success threshold, action format and CEM settings for Push-T: in their code, not
  the paper.
- Whether pymunk is fast enough for our data sizes and for true-physics swaps.
