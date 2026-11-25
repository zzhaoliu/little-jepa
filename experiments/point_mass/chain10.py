"""E23a: 10-step chain training (matches the planner's 10-push horizon), 32x32, 5 seeds.
Records: 12 frames / 11 pushes -> the predictor rolls 10 steps on its own outputs, MSE averaged
over all 10. SAME TOTAL FRAMES as the baseline: 7500 x 12 = 30000 x 3 = 90k frames.
Mechanism check (rule 3): drift after 10 imagined random pushes, |imagined z - real z|, for the
one-step baseline AND the chain-10 predictor (each in its own latent units, so also given
relative to that model's typical latent step size).
Baseline pins: E16's 32x32 row (5.0 +- 4.1). Decision rule: drop if pins don't drop beyond spread.
Run: PYTHONPATH=. python experiments/point_mass/chain10.py"""
import time, numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.planning.cem import CEM
from jepa.evaluation.reaching import make_tasks, run_episodes, score, report
from experiments.point_mass.critic_hindsight import build

start, goal = make_tasks(200)


def drift10(world, agent, n=2000):
    """Random states + 10 random pushes: imagined vs real z after each step. -> (10,) medians,
    and the median latent size of one real step (for scale)."""
    w = PointMassWorld(seed=999)
    s_prev, a0 = w.sample_states(n), w.sample_actions(n)
    s = s_prev
    for _ in range(w.ticks_per_act):
        s = w.step(s, a0)
    enc = lambda a, b, p: agent.encoder(torch.from_numpy(np.stack([world.render(a), world.render(b)], 1)),
                                        torch.from_numpy(p.astype(np.float32)))
    out, steps = [], []
    with torch.no_grad():
        z_im = z_re = enc(s_prev, s, a0)
        for _ in range(10):
            a = w.sample_actions(n).astype(np.float32)
            z_im = agent.predictor(z_im, torch.from_numpy(a))
            s1 = s
            for _ in range(w.ticks_per_act):
                s1 = w.step(s1, a)
            z_new = enc(s, s1, a)
            steps.append((z_new - z_re).norm(dim=1).median().item())
            z_re, s = z_new, s1
            out.append((z_im - z_re).norm(dim=1).median().item())
    return np.array(out), np.median(steps)


scores, drifts = [], {"one-step": [], "chain-10": []}
for seed in [0, 1, 2, 3, 4]:
    t = time.time()
    world, base, _ = build(seed, verbose=False)                       # one-step, for the drift check only
    d, step = drift10(world, base); drifts["one-step"].append((d, step))
    world, agent, critic = build(seed, verbose=False, n_pushes=11, n_records=7500)
    d, step = drift10(world, agent); drifts["chain-10"].append((d, step))
    agent.planner = CEM(cost=lambda zz, gg: critic(torch.cat([zz, gg], 1)).squeeze(1))
    s = score(run_episodes(agent, start, goal), start, goal); scores.append(s)
    print(f"  seed {seed}: reached {s['all'][0]:.1%}, pinned {s['pinned at wall (of all)'][0]:.1%}  "
          f"({time.time() - t:.0f}s)")

print("\ndrift after h imagined random pushes, median, mean over 5 seeds")
print("  (raw latent units, and in units of that model's typical one real step)")
for k, v in drifts.items():
    d = np.mean([x[0] for x in v], 0); st = np.mean([x[1] for x in v])
    print(f"  {k:9s} raw:      " + " ".join(f"{x:5.2f}" for x in d))
    print(f"  {k:9s} in steps: " + " ".join(f"{x / st:5.2f}" for x in d))
report("LEARNED + hindsight critic, 10-step chain training", scores)
