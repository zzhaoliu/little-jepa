# Status (overwritten, never appended; last update 2026-12-08)

**World:** Push-T (world 3; docs/worlds/PUSH-T.md). Point mass and Two-Room are closed
(docs/milestones/).

**Current question:** why does our JEPA latent not encode the T's angle, when LeWM's does?
Running as E50, the time-boxed dead-end check (docs/experiments/PUSH-T.md).

**Done (E50):**

- Part 1: LeWM runs on the M1 from the released model (`~/Projects/le-wm`, branch `mac-local`,
  changes in its LOCAL-CHANGES.md): **87.6%** over 5 seeds (82-92), 8.4 points under the paper's
  96%, so NOT reproduced; cause unknown (timeline: docs/explainers/LEWM.md section 11).
- Part 2, corrected 2026-11-30 (first split leaked): split by demonstration, the linear angle
  R^2 is 0.875 on z (0.890 on 21 unseen demos), 0.940-0.949 on CLS, about 0 for random weights.
  The angle is encoded; z narrowly misses the 0.9 line. See E50's update for all corrections.

- Part 3, 2026-11-30: LeWM on 21 unseen demonstrations 81.9%, on 21 seen ones 88.1%; gap 6.2 points,
  95% interval -0.3 to 13.2: **inconclusive** (difficulty-matched 5.9, same verdict). It plans on
  unseen data, so it is no dead end; more of the same runs would not settle the inflation question.

**E51 paused (2026-12-08, the learner):** back to the main problem. Stage 0 results stand (E51 item 9).

**E52 done (2026-12-08): the data is ruled out.** Our unchanged model on LeWM's frames: angle R^2 0.018 at 20k steps
(guessing level), as on our data.

**E53 (2026-12-08): no result.** The predictor-only run was stopped at 2k steps (the learner chose bisection); the cheap
half (changes 2-7 together) was killed by the OS for memory (exit 137) and froze the Mac. Swap must be freed before any run.

**E53 item 7 done (2026-12-08): SIGReg strength is a lead.** E48's model with LeWM's SIGReg (about our lam 12, was 0.1):
angle R^2 0.362 at 20k steps, rising steadily from -0.13 (controls stay at about 0); median angle error 33 deg (constant
guess 81). By the rule: in between. Cost: pusher R^2 0.77 (was 0.99). LeWM's released z: 0.875. One seed, 40 min.

**E53 items 8-10 (2026-12-08):** at LeWM's SIGReg strength the angle appears and levels off at about 0.77 linear / 0.88 MLP
by 80k; a learning-rate drop gives no jump (+0.008 in 5k; a slow gain not ruled out); the pusher stays lower (MLP 0.83 vs 0.99 in E48). Planning: 2% (unchanged).
Predictor check: imagined T error 1.9x the probe floor (not implicated by its rule); the floor itself is coarse: the T is
read to 17-22 u, the pusher to 22-79 u, against a 20 u tolerance (64 px = 8 u per pixel).

**E53 item 11:** same probe recipe as E51: our best latent places the T 4x worse than LeWM's (median 28 vs 6-7 u; angle
8.9 vs 2.2 deg). Not a 64 px limit: E48 read the pusher to 3.6 u. Precision follows what the training rewards.

**E53 item 12 (overnight):** A, frameskip 5: worse on every readout (T 39 vs 28 u, angle 18 vs 10 deg at 40k): not
implicated. B, low learning rate 85k -> 105k: +0.006 angle R^2, T still 28 u: no slow gain. Planning 0-2% throughout.

**E53 item 13 (pictures, out/e53_viz_*.png):** our planner is far off, not close: closest approach median 126 u / 23 deg
(LeWM 17 u / 2 deg); the bring-up gets closer than E53. Resolution is not the binding limit yet.

**E53 item 14 (LeWM's predictor, our optimiser, 40k):** fails its rule: angle 28.9 deg, T 35.0 u (control 9.8 deg,
27.7 u); linear angle R2 about 0 throughout. Confound: our Adam 3e-4 vs LeWM's AdamW 5e-5 + warm-up.

**E53 item 15 (cost geometry, C):** by its rule not implicated: far-range cost ordering is near zero for E53 (0.06) and LeWM
(0.11) alike; near the goal LeWM's is better (0.47 vs 0.29). Our tasks start twice as far as LeWM's (D 12 vs 6).

**E53 item 16 (simulator swap):** the predictor is the main cause: with true futures our latent cost gets as close as
the true distance (closest D 1.40 vs 1.53; our planner 7.93). Success: S-true 35%, S-latent 20%, ours 0%. The search
also drifts away near the goal (end-state-only scoring suspected).

**E53 item 17 (predictor by horizon):** our predictor barely imagines the T moving (error ~ "nothing moves" guess);
plan ranking vs true futures rho 0.35 at 5 moves, 0.12 at 25. Wrong at short range, compounding on top.

**E53 item 19 (planner comparison):** our planner = LeWM's except move size (72 vs 21 u); S-true with LeWM's move size
40% (was 35%): not the main cause; stops the drift. Next by the rule: S-true on LeWM's own tasks (bug or task difficulty).

**E53 item 20 (S-true on LeWM's tasks):** 30% vs LeWM's 70% on the same 20 tasks: our planning loop is at fault, not
the simulator (replay matches LeWM's record to 0.3 u). Lead: the max-based score D. Our planner results (items 13-19)
all sit on this loop.

**E53 item 21 (LeWM's solver + our simulator + D):** 90% vs our loop's 30% on the same tasks: our planning loop is
broken; all our planning numbers so far are understated. Next: bisect the loop (B: execute 25 then replan; C: CEM details).

**E53 item 22 (our models in LeWM's planner + cost):** E53 100k 10%, bring-up 30%, LeWM 70%, oracle 90% on the same 20
tasks. The loop was most of our 0-2%; the rest of the gap is our encoder + predictor (predictor first, item 17).

**E53 items 18 + 23 (LeWM's predictor design):** pred2 fails its probe rule (T 37 u, angle 53 deg); in LeWM's planner
pred 10%, pred2 0% vs E53 10%: the predictor design is not our gap. Next suspect: the encoder (ViT) or LeWM's whole
recipe, on a cloud GPU (`docs/CLOUD-GPU.md`: the learner chooses provider, GPU, budget).

**E53 item 28 (resolution test, cloud), 20k:** 224 px = far better encoder by probes (angle 3.7 vs 12.7 deg), but planning
is limited by the PREDICTOR: with true futures our 64 px encoder plans at 90% (= the true distance); with our predictor
5% (r224 0%). r224 training to 40k on the Pod for the rule's verdict. Item 29: LeWM's planner ported, bit-identical.

**Cloud GPU ready (E53 items 24-26, `docs/CLOUD-GPU.md`):** RunPod set up and verified; setup ~5 min from a 190 KB upload,
data rebuilt on the Pod. E53 pred setting: RTX 4090 0.036 s/step ($0.89/h), RTX 2000 Ada 0.042-0.046 s/step ($0.24/h),
M1 0.275. Cloud data differs from the Mac's (machine, not code; same on every Pod): rerun controls on the cloud and
treat cloud vs Mac like different seeds. No large uploads or downloads: build data where used, bring back logs.

Nothing is running.

**Next: the learner's choice.** Left of LeWM's recipe: its predictor (transformer with AdaLN, 3 targets, history 3) and its
encoder (ViT, 224 px). Latest checkpoints: out/cache/pusht/e53_sigreg_100000_seed0.pt, e53_fs5_40000_seed0.pt.
Machine: free memory >= 30%, watchdog at 15%.

**Waiting on:** the learner.
