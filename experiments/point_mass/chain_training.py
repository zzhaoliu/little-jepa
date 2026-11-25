"""E23: does a 2-step chain loss reduce wall pins? 32x32, 5 seeds, E13 agent otherwise unchanged.
Training records: 4 frames / 3 pushes (instead of 3 / 2); the predictor rolls 2 steps on its
own outputs, MSE averaged over both steps. Same 30k records, same 3000 steps.
Baseline = E16's 32x32 row (same seeds; one-step training is bit-identical, checked).
Decision rule (set before running): drop chain training if pins don't drop beyond the spread.
Run: PYTHONPATH=. python experiments/point_mass/chain_training.py"""
import time, numpy as np, torch
from jepa.planning.cem import CEM
from jepa.evaluation.reaching import make_tasks, run_episodes, score, report, REACHED
from experiments.point_mass.critic_hindsight import build

start, goal = make_tasks(200)
scores = []
for seed in [0, 1, 2, 3, 4]:
    t = time.time()
    world, agent, critic = build(seed, verbose=False, n_pushes=3)
    agent.planner = CEM(cost=lambda zz, gg: critic(torch.cat([zz, gg], 1)).squeeze(1))
    final = run_episodes(agent, start, goal)
    s = score(final, start, goal); scores.append(s)
    d = np.linalg.norm(final[:, :2] - goal[:, :2], axis=1)
    miss = d[d >= REACHED]
    print(f"  seed {seed}: reached {s['all'][0]:.1%}, pinned {s['pinned at wall (of all)'][0]:.1%}, "
          f"misses {len(miss)}, median miss {np.median(miss) if len(miss) else 0:.3f}  ({time.time() - t:.0f}s)")
report("LEARNED + hindsight critic, 2-step chain training", scores)
