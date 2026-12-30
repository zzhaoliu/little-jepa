# Experiment logs

One log per world, append-only: an entry is written when the experiment is set up (rules before
running) and finished when it has run. Entries are records: later evidence goes into a NEW entry
(or BOARD.md), never into an old one, except a dated "Update:" line pointing forward.

| log | world | entries |
|---|---|---|
| [POINT-MASS.md](POINT-MASS.md) | point mass | E1-E29 |
| [TWO-ROOM.md](TWO-ROOM.md) | Two-Room | E30-E45 |
| [PUSH-T.md](PUSH-T.md) | Push-T | build log, E46- |

Scripts: `experiments/<world>/<name>.py`, run from the repo folder with
`PYTHONPATH=. .venv/bin/python experiments/<world>/<name>.py`. Single seed unless stated, so
single-seed results are hints, not laws. Method rules: docs/PLAYBOOK.md (their one home).

## Entry template (from E54 on; agreed 2026-12-14)

| part | who writes it |
|---|---|
| **Question and hypothesis** | the learner |
| **Prediction**: what we will see if it is true, and if it is false | the learner, before the run |
| **The one change, the control, the rule** (pass / fail / stop, in meaningful units) | agreed before the run |
| **Observed**: numbers, per seed where it matters; run time and cost in one line | Claude |
| **Interpretation and diagnosis** | the learner; Claude's is marked tentative |
| **Next step** | the learner |

Rules:
- **One question, one entry, one number.** A follow-up question is a new entry, never another item in the old one.
- **At most one page** (about 60 lines). Pictures and full tables go to out/, with the path in the entry.
- **Cloud and tool notes go to docs/CLOUD-GPU.md**, method lessons to docs/PLAYBOOK.md, not here.
- Add a row to the log's index (question, verdict), then run `.venv/bin/python docs/experiments/reindex.py`.

*Why:* E53 broke all of these. It grew to 34 items and over half of PUSH-T.md, its title no longer said what was in it, and
the learner's prediction went missing. Older entries (E30-E53) used an 8-part template, now in git history, and keep
their format.

## Terms used in the point-mass and Two-Room logs (read first)

**Who plans.** Every agent here plans the same way: CEM imagines many sequences of pushes,
gives each imagined state a COST, and picks the sequence with the lowest total cost (summed over
the imagined steps). Only two things vary between experiments:

- _what it imagines with_: the **oracle** uses the true state and true physics (`world.step`);
  the **learned** agent uses z from its encoder and imagines with its learned predictor.
- _what the cost is_ (below).

**Costs** (the score of one imagined state, compared with the goal):

- **Euclidean cost**: squared difference between the imagined state and the goal state, summed
  over its numbers. For the oracle: (x, y, vx, vy) vs (goal x, goal y, 0, 0). For the learned
  agent: the 16 numbers of z vs z_goal ("latent distance"). Needs no training.
- **Critic cost** (TC): a small neural network that takes (state here, goal) and outputs ONE
  number: its estimate of "how many more pushes until I have arrived". The planner calls the
  network; nothing is counted at planning time.

**Intrinsic cost (IC)**: a fixed rule, never trained, that says only "arrived or not":
IC = 0 if arrived, 1 otherwise (one push spent). "Arrived" = within 0.05 of the goal AND
speed < 0.05 ("there and still"). The critic is trained to predict the SUM of future IC, i.e.
the number of 1s still to pay = pushes until arrival.

- **true-state IC** (E11): arrival judged from the true state.
- **latent IC** (E12): arrival judged from z: latent distance to the goal observation below a
  threshold (thr), calibrated as the typical latent distance of a 0.05 position offset.

**How the critic is trained** (it starts as a random network, outputting garbage):

1. _Explore_: random walks (3000 walks x 30 random pushes), recorded.
2. _Make examples_ (code with loops/conditions, on the recorded walks): pick a moment j where
   the walk was arrived-and-still at some spot; that spot becomes a goal. Pick an earlier moment
   i in the same walk. Search forward from i for the FIRST moment the walk satisfies IC for that
   goal. Label = that moment - i (pushes). This is hindsight relabeling: "where I ended up
   becomes a goal I did reach".
3. _Supervised learning_: the network sees (state at i, goal) -> must output the label.
   It learns to generalise to states and goals that were never in the walks.

- **"critic (MSE)"** = trained with plain squared error. Learns roughly the AVERAGE label.
- **"critic (asymmetric)"** = trained with a weighted squared error: when the network says MORE
  pushes than the label, the error counts 0.9; when it says fewer, 0.1. Overestimating is 9x
  costlier, so it settles near the LOW end of the labels: closer to "fewest pushes".
- Neither is guaranteed to give the true MINIMUM: a random walk's first arrival is only an
  upper bound. The exact minimum needs the step rule (Q-learning, see IDEAS / chat 2026-10-30).
- "MSE" in a critic's name is about how the NETWORK was trained, not about the planner's cost.

**Score columns** (all out of the same tasks, judged by the TRUE final state):

- **all**: % of tasks reached. **wall goal** / **centre goal**: % reached among tasks whose goal
  is within 0.1 of a wall (70 tasks) / not (130). **long** / **short**: start-goal distance
  above / below 0.5.
- **pinned**: missed, dot pressed against a wall. **far miss**: ended > 0.3 from the goal.
  **other miss**: missed, neither pinned nor far (close but not within 0.05).
- **reached AND still**: reached and speed < 0.05 (the IC's meaning of arrived).
- **cross-table**: rows = task type (WHERE the goal is), columns = outcome (HOW it ended); each
  row sums to 100%.

Older noise warning (2026-11-04, E4-E9): with 20 tasks a score varies by about ±2 tasks from luck
alone; only big gaps (0 vs 16, 13 vs 20) are evidence. From E10 on: 200 fixed tasks
(`jepa/evaluation/reaching.py`, seed 123), 5 seeds for comparisons.
