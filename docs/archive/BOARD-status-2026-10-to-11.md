# Archive: BOARD.md's "Where I am" and "agent part by part" sections, as last written (2026-11-24)

Frozen record, not maintained. Moved out when BOARD.md became knowledge only and STATUS.md took
over "where I am" (2026-11-24 reorganisation, docs/PLAYBOOK.md section 9). The same history, told
as causes, is in docs/milestones/MILESTONE-1.md and docs/milestones/MILESTONE-2.md; details in docs/experiments/.

## 1. Where I am (2026-11-21)

- **Two-Room is closed** (docs/milestones/MILESTONE-2.md). Agent: pixels -> JEPA world model (48k steps, random
  data) -> CEM planner scoring with the TD critic. **91.9% success, 93.7% reached** (5 seeds x
  200 tasks); open goals 98.5%. The world model is no longer the limit (a critic on the true
  state with true physics: 90.4%).
- What is left: hairline misses at wall goals (the cost's "free stillness" meets a sharp
  success line), and 1% systematic misses where the planner trusts plans imagined through the
  inner wall.
- **Next world (learner, 2026-11-21): Push-T** (pushing a T-shaped block to a goal pose; a
  benchmark with published results). Draft spec with the benchmark's physics from its source
  code: `docs/worlds/PUSH-T.md`. Decided: our own world class with gym-pusht's exact physics,
  64x64 frames + CNN encoder, biased exploration then play, DINO-WM-style goal images as the
  main test, touch later. Built (2026-11-21): the world (matches gym-pusht step by step), the
  explorer (T moves in 49% of moves vs 6% random), the episode viewer, RGB frames, the CNN
  encoder. GPU benchmark: the M1 CPU is no use for the CNN (0.6-1.4 s per step); the M1 GPU in
  half precision about 1 h per world model (width 16). Cloud: researched, learner to choose.
  **E46 (look):** the first world model's encoder ignored the images: z = a function of the
  previous move (zeroing the move makes z constant), so prediction was trivial and the held-out
  error tiny. New standard checks: `input_sensitivity`, `state_probe`. Diagnosis: the CNN units
  had died (up to 100%). Cloud: Modal free credits first (learner, 2026-11-23).
  **Bring-up baseline** (single-frame encoder, history-2 residual predictor, GroupNorm + SiLU,
  lr 3e-4, no norm on z): training healthy; at 3k steps the T position is encoded (R^2
  0.87-0.89), the pusher position partly, the T angle not yet. **30k steps:** pusher position
  0.98, T position 0.82, **T angle absent at every level of the encoder** (the CNN never learned
  it; supervised it does): the objective gives no reason to. Blocks planning to T poses.
  **E47:** neither the SIGReg weight (0.1 collapses, 10 loses the pusher) nor more contact data
  brings the angle in. An MLP on TRUE states learns contact dynamics only slowly and roughly
  (100k steps: 10-move T error 27 u). Candidates left: masked prediction in each frame, a spatial
  latent (DINO-WM), a task signal into the encoder. Read LeWM (our closest relative: from pixels,
  SIGReg, one vector per frame; Push-T 96%; its latent HAS the angle). **E48:** LeWM's latent
  (D 192, BatchNorm projector) still lacks the angle (z uses 5.5 of 192 dims). Planning eval built
  (LeWM's protocol): **2% success (T only 12-16%)** for both models. LeWM differences left: data
  (100x, expert), frameskip 5, transformer predictor, resolution, training length.
  **E49 (overnight):** frameskip 5, 5x data, and all three together: still no angle; together they
  even lost the T position (pusher only). The "turning" explorer did not make the T turn more, so
  purposeful rotation is untested. No model plans (0-6%). Left: purposeful (expert-like) data,
  much longer training (LeWM ~0.3-3M steps vs our 10-30k), transformer predictor, 224 px ViT.
  Open questions carried over: MILESTONE-2 Part 5.
- The history below is kept as it was written.

- **Agent today:** pixels -> JEPA world model (retrained on its OWN episodes, 3 rounds) -> CEM
  planner scoring with a **TD critic** (step rule, model-based best next push; critic data =
  random walks). Reaches **99.5%** of 200 tasks, **95.9% reached AND still**, wall goals 99.1%,
  wall-goal pins 0.6% (32x32, 5 seeds). (E29 branch A)
- **Open:** the critic still cannot learn from own episodes. The way its data is built gives
  "0 pushes to go" only to the exact rested end moment, so "already there but hovering" is
  taught as far, and the agent collapses (E27, E29 B). Here walks-only is enough (1-2 misses
  per 200), so this world can't show a fix HELPS; carried into the next world.
- **Next (decided 2026-11-17):** grow the world step by step, one change at a time, fixing what
  breaks. Now: **Two-Room** (inner wall + door; `docs/worlds/TWO-ROOM.md`). World done: `TwoRoomWorld` with the collision rule
  (Claude coded it, I specified and reviewed it; 12 tests pass). **Corrected
  2026-11-18 (my catch):** "where it lands" can't tell which surface was touched first, and a
  path can cut a wall corner while both ends are free (0.21% of random ticks, about as many as
  door passages). The rule is now first contact along each tick's straight path; there are 3
  new tests. **E30 done (2026-11-18):**
  - Two-Room is much harder than predicted: newborn 77% (I said 99), fine-tuned from the point
    mass 83%.
  - Transfer HELPS: +9 at 10% data, +6 at 100%.
  - Failures are NOT mainly about crossing rooms: same room fails 20% too, and there is no clear
    effect of path length (so no hierarchy signal yet).
  - Zero-shot 3.6% and forgetting (back to the open table: 39%): the agent depends on its exact
    background.
  - Failure detectors: the critic's final value (AUROC >= 0.83) and the TD shortfall (>= 0.81)
    work; surprise does not.
  - **E31 background probe:**
    - the wall stripe throws the point-mass encoder's z OFF its map (moved 7.4, twice the map's
      spread);
    - position readout 0.039 -> 0.176; velocity lost. This explains the zero-shot collapse.
    - Rule NO only on a threshold I set without calibrating; the effect is 4x the margin.
    - The newborn's OWN encoder is fine in Two-Room in FREE SPACE (0.048). Wall-contact states
      were not probed. Encoder and predictor are trained jointly, so both may be weak there (my
      correction).
  - **E32 done:** play-retrain on Two-Room (world model only) takes 77.0 -> 92.8% reached:
    - same room 94%, detour 91%, inner pins 3.1%;
    - the random-data control stays at 79.3%; all 3 rules YES; my predictions were close;
    - own records cross the door no more often than random. The gain comes from covering the
      planner's own states (wall contact, braking), not from rare events.
    - Retraining is noisy here (control -9 to +5 between rounds).
  - **Decided (2026-11-18): fix the known issues before a harder world.** No hand-set arrival
    threshold inside the agent. My suspect is the data: goals only ever come after 3 hard zero
    pushes, so the agent may learn to stop by coasting instead of braking, and the critic may
    overcharge moving states near the goal.
    - **E33 done (diagnosis):**
      - BEHAVIOUR bias NO. Even the oracle coasts ~80% near the goal: our friction removes 2/3
        of the speed every push, so resting is nearly optimal here. Arriving at top speed, the
        agent brakes as often as the oracle and ends still 97.2% (oracle 95.0%).
      - VALUE bias YES, small: fast states near the goal are overcharged by about 1.1 pushes.
      - The remaining "still" gap on standard tasks is not about braking.
      - The real failure of the rest recipe is still E29 B (critic from own episodes). Fixes
        (A) goals from any future moment, or (B) a contrastive critic, would address both,
        without thresholds.
    - **Chosen: (A)** (learner, 2026-11-19: more general; contrastive judged hard to scale).
      **E34 done:**
      - A does no harm on reached (78.0 vs 77.0) and removes the overcharge, but OVERSHOOTS:
        moving-at-goal states are now undercharged (−0.57 against truth).
      - Reached AND still drops 72.3 -> 65.5 (5 of 5 seeds): it gets there but doesn't settle.
      - The bias rule was one-sided, so it passed anyway. Lesson: two-sided bias rules.
      **E35 done:**
      - A + own episodes still COLLAPSES (30.7%, as E29 B's 31.8%). Recipe A doesn't touch the
        root cause: "0" only at the exact moment i = j.
      - Own episodes hover near the goal for about 25 moments. Near-identical inputs get target
        0 OR 1 + V, so V = (1 − p) / p: several pushes even exactly at the goal (4.4).
      - A is also worse without own episodes (85.7 / 70.6 vs the rest recipe's 92.8 / 87.2), so
        the default stays the rest recipe.
      - Fix candidate, no threshold: a QUASIMETRIC critic, 0 for a state and itself by
        construction, nearly 0 for nearly identical states (QRL). Decision pending.
      - **Step 0 toy** (`experiments/two_room/toy_quasimetric.py`, `out/toy_quasimetric.log`, 30 s):
        a 6-state one-way chain, with and without 20-moment hovers.
        - With hovers: s0 -> s5 (truth 5): COUNT 12.3, TD 6.4, QRL 5.1. Hover moments
          (truth 0): COUNT 2.4, TD 1.6, QRL 0.4.
        - Backwards (impossible, never in the data): COUNT and TD answer about −1.3 (nonsense);
          QRL answers about 90 (far).
        - Stitching s0 -> s5 from 4-push walks: QRL 5.15.
        - The multiplier settles by itself (about 23).
      - QRL critic in `jepa/planning/costs.py + critics.py` (`Quasimetric`, `train_qrl`, `QuasimetricCost`), explained
        slowly in `docs/explainers/QRL-CRITIC.md`.
      - **E36 done: QRL is worse** (64.7 / 43.5 vs TD 77.0 / 72.3; all 3 rules NO) and 5.5x
        slower to train.
        - The anchor works (0.65 at the goal vs TD 2.40), but distances near the goal are FLAT
          (moving at 0.3 reads 0.96, truth 1.45), so it barely values stopping.
        - Likely cause: random-pair spread almost never pulls on short distances in a continuous
          world. The 6-state toy hid it.
        - **Decided (learner, 2026-11-19): fix QRL's locality instead of mixing in TD**
          (Occam: a clean method fixed where its theory says). E37 (drafted): half the spread
          pairs local (same walk, 1-10 moments apart). Risk to watch: local pairs may separate
          near-identical moments ("rest pairs" look).
        - **E37 done: local pairs help a little** (70.8 / 47.2) **but don't fix the flatness**
          (−1.10). All rules NO. Rest pairs stay close (0.11): no separation.
          - The E36 hypothesis is mostly refuted. Untested candidates: missing "same place,
            different speed" pairs; QRL measures exact-state distance vs our tolerance truth;
            network resolution.
          - The TD rest recipe is still the best critic. Lesson: test the assumed cause cheaply
            before the next fix; save weights.
        - **E38 done (three single-cause checks):**
          - Valid tests show QRL orders FAR distances as well as TD (rank 0.92 vs 0.94), but has
            no NEAR ordering at the goal (0.12 vs TD 0.67, ranks with ties averaged): it can't tell settled from moving.
          - Neither link spread nor 4x width helps (both slightly worse).
          - TD width 64-256 makes no difference.
          - **QRL parked by rule.** The TD rest recipe stays.
          - Open: TD's own near ordering is 0.67, where "still" is decided. Encoder and
            predictor widths are still unchecked.
        - Heat maps (`experiments/two_room/critic_heatmaps.py`, `out/critic_heatmaps.png`, seed 0,
          rank colour): TD and QRL both learn the wall (path-length agreement 0.97); plain latent
          distance doesn't (0.81). At the goal, all three form a bowl in velocity.
      - **Failure analysis** (E30 per-task records, `experiments/two_room/failure_analysis.py`):
        - Newborn: 55% of failures are at or one radius off the goal (near miss at a median 1.3
          radii, or not settled); 33% are inner-wall pins on detours (median 2.9 radii).
        - Fine-tuned: mostly inner-wall pins (54%, median 5.7 radii).
        - No far misses anywhere.
      - **E39 done:** the near-goal weakness is SYSTEMATIC, not under-training.
        - TD's far ordering is done by 5k steps; its near ordering creeps 0.57 -> 0.66 over 40k
          (PLATEAU by rule).
        - QRL's near ordering never forms (0.09-0.16).
        - **E40 swap test: the near-goal failures come from the PREDICTOR.** True physics
          imagining fixes 91% of them (chance 39%; more search 43%). The critic is good enough
          once the imagination is right; my critic suspicion was wrong.
        - **E41: the world model was UNDER-TRAINED all along.**
          - 4x longer JEPA training (3k -> 12k steps) takes the newborn from 77.0 to 90.6%
            reached (success 72.3 -> 88.4); near-goal fails 15.2 -> 3.7 (5 of 5 seeds).
          - A wider predictor helps reached (+11) but less; a wider encoder does nothing.
          - **Confound warning:** every experiment used 3k steps. E30 "transfer helps" may be
            just "more steps" (the fine-tuned agent had 6k). E32's play gain was measured on an
            under-trained base. Recheck both.
          - Next: where longer training stops paying; matched-steps transfer; play loop on the
            better base.
        - **Method, decided 2026-11-20:**
          - Verify a diagnosis by intervention (swap with the truth) before building a fix.
          - Every training gets standard diagnostics: `jepa/tools/diagnostics.py` (held-out learning
            curve with one-step and 10-push error and a fitted trend line, train vs held-out
            gap, z spread; order-based tests for costs).
          - Knob order: training length and learning rate first, then width, then architecture.
          - Reading: Google's Deep Learning Tuning Playbook; Karpathy's "A Recipe for Training
            Neural Networks".
          - The module flags the 3k run as STILL IMPROVING (−16% in the last quarter).
        - **E42 (done):** reached 12k 90.6 / 24k 91.7 / **48k 93.7**; lr 3e-4 88.1, 3e-3 87.1.
          - Rules: 24k pays NO; 48k pays YES, exactly at the threshold (+2.0 over 24k); LR
            matters YES, and 1e-3 (the default) is the best of the three.
          - The gain is mostly reliability: the spread of reached across seeds goes 5.5 -> 1.5
            points (seed 3: 80 -> 94). Against 12k, 48k is higher in only 2 of 5 seeds.
          - Held-out one-step error plateaus at about 12k; after that the train/held-out gap
            grows (1.2 -> 1.4). No reason to go past 48k.
          - **The one-step curve is not a good stand-in for task runs:** LR3e-4 matches its
            error but does worse on the task. The 10-push error tracks the task better. The
            plateau verdict flips on checkpoint noise (±15%).
          - **Decided:** 48k is the default (`WM_STEPS` in `jepa/agent.py`); change later if needed.
          - **Diagnostics changed:** `WorldModelReport` now also shows the held-out 10-push
            error. No verdict any more (no single threshold fits every curve): a fitted trend
            line (LOWESS) is drawn over the noisy checkpoints, and the person judges.
          - First look with it (seed 0, 48k, `out/learning_curve_check.png`): the 10-push
            held-out error's trend is lowest at about 16-22k (0.104) and drifts up to 0.118 by
            48k, while train error keeps falling (gap 1.34). It looks like mild over-fitting of
            multi-step imagination. Weak evidence: one seed, the drift is inside the dots'
            scatter, and the task (E42) did not get worse at 48k. Watch it; no change.
        - **E43 (drafted, rules to agree):** swap test on all 81 failures of the 48k agent
          (outer-wall pin 29, inner-wall pin 23, not settled 18, near miss 11). Which part
          causes them: predictor, search, or critic? Only then data vs capacity (a 2x2 at 48k)
          if the predictor is still to blame. The E30 transfer recheck waits.
        - **E43 (done):** BASE reproduced E42 exactly. Of the 81 failures:
          - ~33 fragile (a reseed alone fixes them: most not-settled and near misses);
          - ~22 the predictor's (true physics fixes them, chance doesn't; mostly pins);
          - ~25 left even with true physics + 4x search: 24 of 25 are pins, goals mostly near
            the outer edge. Critic, encoder or horizon.
          - Rules: predictor a cause YES (67.9% vs need 65.7%, just); search NO; critic-or-
            encoder main cause NO. Predictor's share fell from 91% (E40, 3k) to 68%.
          - **Look after E43:** the leftover "pins" end 0.05-0.08 from goals that sit ~0.05 from
            a wall, pressed against it. Goals 0.045-0.07 from a wall: 31 of 200 tasks, 43 of 81
            failures (fail 20-36% vs 1.5% for open goals). The critic orders goal < pin rightly
            but rates the wall spot as closer than it is. The miss is under one pixel.
        - **E44 (done):** a TD critic on the TRUE state with true physics (no pixels, no
          encoder, no learned model): success 90.4%, against 91.9% for the 48k agent. Wall goals
          (0.045-0.07 from a wall) fail 26% with it too (48k agent 28%; open goals 2-3%).
          - Rules: encoder a cause YES by the rule, but read as NO: the rule was on selected
            failures (regression to the mean); totals show no gain from perfect perception.
            Critic recipe a cause YES.
          - Different systems fail on different tests (20 of ~90 shared); a reseed flips half.
            The failures are borderline: the wall spot ends a hair outside the 0.05 radius.
          - **The world model is no longer the limit on these tasks.** What's left: the cost
            (stillness against a wall is free) and how success near walls is scored.
          - **Final distances (replay):** 71 of 81 failures end within 0.1 of the goal, nearly
            all wall goals (radius 0.06 -> 95.1%, 0.07 -> 96.0%; open goals 98.5% at any
            radius). 10 real misses (1% of tests): 5 cross-room tasks stuck on the inner wall
            (no door found), 2 still moving through the door area, 3 corner pins.
          - **The 10 far misses are NOT a quirk** (learner's hypothesis, confirmed by a look):
            the planner picks plans its predictor imagines passing THROUGH the inner wall;
            really the dot slides along it. Imagined vs real plan end 0.27-0.43 (elsewhere
            ~0.1). The search exploits the model's error at wall contact (as E21-E22).
          - **How widespread (all 40k pushes):** imagination is +25% worse touching the inner
            wall (0.115 vs 0.09), but on average the chosen plans are no worse-imagined than
            random ones (no broad exploitation). The far misses are the tail made persistent:
            stuck at the wall, the same wrong plan repeats every push.
        - **E45 (done):** play on the 48k base, 3 rounds. Play helps NO (+1.9 over control, 3/5
          seeds); far misses fixed NO (10 -> 8); wall imagination better YES (0.117 -> 0.085,
          -27% after one round).
          - Play improves the world model, but success stays at 92-93%: the world model is no
            longer the limit (E44 ceiling 90.4). E32's +13 came from the under-trained base.
          - Unexplained: control falls BELOW round 0 (88.8-90.0 vs 91.9). Possibly retrain noise.
        - **Compute profile** (`experiments/compute/profile_compute.py`, `out/profile_compute.txt`, run
          alone):
          - One E45 seed alone: world-model training 65%, critic 25%, planning 10%. The world
            engine is negligible except in true-physics swaps.
          - World-model step 14 ms alone, but about 40 ms when 5 runs share the machine: the
            parallel runs slow each other 2.5x (shared memory, slow efficiency cores).
          - The M1 GPU gives no gain at this size (13 vs 14 ms): our networks are too small;
            4 CPU threads give 1.4x.
          - So today's limit is the number of fast cores, not arithmetic. More cores (cloud CPU)
            would help now; a GPU only once the models grow (higher resolution, CNN encoders).
        - **Two-Room CLOSED (learner, 2026-11-21).** Summary, reflection and lessons in
          `docs/milestones/MILESTONE-2.md`. Next world: to be chosen.
          - **Decided (learner, 2026-11-20):** no score-chasing on the wall-goal quirk. Close
            Two-Room with a milestone doc (summary, reflection, lessons), then the next world.
            Play-and-retrain at 48k stays an open question for the next world.
        - **Knobs inventory:** `docs/KNOBS.md`, every setting with its value and whether it was
          ever checked. Never checked: planner horizon, elites, warm start; latent size; batch
          size; most critic settings. Several were checked only on the old 3k model.
    - The wall-contact probe is still worth running. It can show THAT the encoder improved, not
      how much of the gain is the encoder's. Random walks give 3x fewer cross-room
  critic examples (17.9 -> 5.3%), so cross-room tasks are where to look first.
- **Code:** cost terms and critic trainers now live in `jepa/planning/costs.py + critics.py` (moved, verified identical).

## 2. The agent, part by part

| Part | What it is now | Why this way | Status |
|---|---|---|---|
| World | 2D point mass with friction and walls, 32x32 pixels, pushes held 5 ticks | simplest world with walls and inertia | settled |
| Encoder | MLP: 2 frames + previous push -> z (16 numbers) | one frame can't show velocity (E1 probe: vx .94, vy .88) | settled |
| Predictor | MLP: (z, push) -> next z, trained one step at a time | chains and ensembles didn't help pins (E23a, E24) | settled for now |
| World-model data | 30k random records + the agent's own episodes, 3 rounds of play -> retrain | own states cut wall pins 11 -> 4% (E26), with TD critic 4.3 -> 0.6% (E29); same amount of random data doesn't | settled |
| Training loss | prediction MSE + λ·SIGReg, λ = 1, 64 directions | λ=0 collapses, λ=10 loses position (E1) | settled |
| Cost | `jepa/planning/costs.py + critics.py`. TD critic on (z, z_goal), trained on random walks only: "pushes until there and still"; target 1 + min V_slow over {real next, stay, 7 imagined pushes}; plain MSE | same data as E13: 89.9 -> 97.5%, still 84.9 -> 95.5% (E28); hindsight critic beat latent distance 79 -> 88.5% (E13) | settled |
| Planner | CEM, 10-push horizon, 300 samples, 5 rounds, start std 0.5, replan every push | start std 0.5 took the oracle 13 -> 16/20; more search didn't help (E4) | settled |
| Stopping | none: every episode uses 40 pushes | self-stop needs its own threshold; removing it changed nothing (E13) | decided |
| Goal | a picture of "there AND still" | my decision: no compromise on stillness | decided |
