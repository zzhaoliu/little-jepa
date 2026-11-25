"""E16: is precision limited by image resolution? The E13 agent (hindsight critic on z, no
self-stop, 40-push budget) at 32x32 vs 64x64, 5 seeds each, same 200 tasks.
Same PHYSICAL blob: blob_px = 1 at 32, 2 at 64 (sd = blob_px / (res - 1) of the box).
Besides the usual scores: median miss distance of the misses (are they near misses?).
Run: PYTHONPATH=. python experiments/point_mass/resolution.py"""
import time, numpy as np, torch
from jepa.planning.cem import CEM
from jepa.evaluation.reaching import make_tasks, run_episodes, score, report, REACHED
from experiments.point_mass.critic_hindsight import build

start, goal = make_tasks(200)
SEEDS = [0, 1, 2, 3, 4]
SETTINGS = {"32x32": dict(res=32, blob_px=1), "64x64": dict(res=64, blob_px=2)}

for name, wk in SETTINGS.items():
    scores = []
    for seed in SEEDS:
        t = time.time()
        world, agent, critic = build(seed, verbose=False, **wk)
        agent.planner = CEM(cost=lambda zz, gg: critic(torch.cat([zz, gg], 1)).squeeze(1))
        final = run_episodes(agent, start, goal, world_kwargs=wk)
        s = score(final, start, goal); scores.append(s)
        d = np.linalg.norm(final[:, :2] - goal[:, :2], axis=1)
        miss = d[d >= REACHED]
        print(f"  {name} seed {seed}: reached {s['all'][0]:.1%}, pinned {s['pinned at wall (of all)'][0]:.1%}, "
              f"misses {len(miss)}, median miss {np.median(miss) if len(miss) else 0:.3f}  ({time.time() - t:.0f}s)")
    report(f"LEARNED + hindsight critic, {name}", scores)
