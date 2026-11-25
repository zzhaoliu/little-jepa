"""E24: ensemble of 5 predictors, plan cost = mean critic + beta * disagreement. 32x32, 5 seeds.
One-step training; the 5 predictors share the encoder (one map), each from different random
starting weights, trained together (loss = their average MSE + SIGReg).
Per imagined step: critic on each member's z -> 5 values; cost = mean + beta * std.
beta = 1, fixed before running (one push of disagreement costs as much as one push to go).
Control row: beta = 0 (average of 5 imaginations, no penalty) separates "averaging" from
"penalizing disagreement".
Baseline: E16's 32x32 row (pins 5.0 +- 4.1). Decision rule: drop if pins don't drop beyond spread.
Run: PYTHONPATH=. python experiments/point_mass/ensemble.py"""
import time, torch
from jepa.planning.cem import CEM
from jepa.models.predictors import EnsemblePredictor
from jepa.evaluation.reaching import make_tasks, run_episodes, score, report
from experiments.point_mass.critic_hindsight import build

start, goal = make_tasks(200)
rows = {1.0: [], 0.0: []}


def ens_cost(critic, beta):
    def cost(z, g):                                    # z (K, M, D), g (M, D) -> (M,)
        c = critic(torch.cat([z, g.expand_as(z)], -1)).squeeze(-1)    # (K, M) pushes to go
        return c.mean(0) + beta * c.std(0)
    return cost


for seed in [0, 1, 2, 3, 4]:
    t = time.time()
    world, agent, critic = build(seed, verbose=False, predictor=lambda: EnsemblePredictor(K=5, D=16))
    for beta in rows:
        agent.planner = CEM(cost=ens_cost(critic, beta))
        torch.manual_seed(0)
        s = score(run_episodes(agent, start, goal), start, goal); rows[beta].append(s)
        print(f"  seed {seed}, beta {beta}: reached {s['all'][0]:.1%}, "
              f"pinned {s['pinned at wall (of all)'][0]:.1%}")
    print(f"  ({time.time() - t:.0f}s)")
report("ENSEMBLE of 5, beta = 1 (penalize disagreement)", rows[1.0])
report("ENSEMBLE of 5, beta = 0 (control: average only)", rows[0.0])
