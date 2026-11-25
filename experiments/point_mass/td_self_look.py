"""E29 look: why does the TD critic trained on own episodes (branch B) collapse the agent?
Guess: own episodes make only the exact RESTED moment (3 zero pushes) worth ~0; every state
right after a non-zero push looks several pushes away regardless of position, so the critic's
sense of POSITION flattens and the planner stops moving.
Test (seed 0, the round-0 agent: same encoder + predictor, only the critic differs):
  critic A = TD on walks; critic B = TD on walks + 200 own practice episodes (as E29 round 1).
  For each of the 200 eval goals, probe states at distance d from the goal (toward the start):
    STILL  : frames (here, here), previous push 0
    PUSHED : frames (here, here), previous push = a typical planner push (size 0.3, random dir)
  -> critic value vs d for A and B. Position sense = how much V rises from d = 0 to d = 0.3.
Then eval reached with each critic (same world model).
Run: PYTHONPATH=. python experiments/point_mass/td_self_look.py"""
import numpy as np, torch
from jepa.evaluation.reaching import make_tasks, score
from experiments.point_mass.critic_hindsight import build
from experiments.point_mass.td_critic import train_critic_td
from experiments.point_mass.self_data import run, eval_start, eval_goal

seed = 0
keep = {}
world, agent, _ = build(seed, verbose=False, keep=keep)
cA = train_critic_td(world, agent.encoder, agent.predictor, keep["walks"], seed, verbose=False)
o = run(agent, cA, *make_tasks(200, seed=1001), world, record=True, rest=3)
cB = train_critic_td(world, agent.encoder, agent.predictor, keep["walks"], seed, verbose=False, extra=o["episode"])

g = eval_goal[:, :2]
u = eval_start[:, :2] - g
u = u / np.linalg.norm(u, axis=1, keepdims=True)                          # direction toward the start
rng = np.random.default_rng(0)
ang = rng.uniform(0, 2 * np.pi, len(g))
typical = np.stack([np.cos(ang), np.sin(ang)], 1).astype(np.float32) * 0.3
enc = agent.encoder
with torch.no_grad():
    gf = torch.from_numpy(world.render(eval_goal))
    zg = enc(torch.stack([gf, gf], 1), torch.zeros(len(g), 2))
    print(f"{'d':>5s} | {'A still':>8s} {'A pushed':>9s} | {'B still':>8s} {'B pushed':>9s}   (pushes to go, mean over 200 goals)")
    for d in [0.0, 0.02, 0.05, 0.1, 0.2, 0.3]:
        st = np.zeros((len(g), 4), np.float32); st[:, :2] = np.clip(g + d * u, 0, 1)
        f = torch.from_numpy(world.render(st)); fr = torch.stack([f, f], 1)
        zs, zp = enc(fr, torch.zeros(len(g), 2)), enc(fr, torch.from_numpy(typical))
        V = lambda c, z: c(torch.cat([z, zg], 1)).squeeze(1).mean().item()
        print(f"{d:5.2f} | {V(cA, zs):8.2f} {V(cA, zp):9.2f} | {V(cB, zs):8.2f} {V(cB, zp):9.2f}")
for name, c in [("A", cA), ("B", cB)]:
    s = score(run(agent, c, eval_start, eval_goal, world)["final"], eval_start, eval_goal)
    print(f"eval with critic {name} (same world model): reached {s['all'][0]:.1%}")
