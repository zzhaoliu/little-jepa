"""E21: the plans CEM actually converges to, at the pinned states. 32x32, 5 seeds.
At each pinned state (as E17/E19), run CEM twice, same critic:
  plan A = with LEARNED imagination,  plan B = with TRUE imagination (E19's diagnostic).
Keep each full 10-push plan (CEM.last_plan) and score BOTH plans in BOTH worlds:
  imagined total = sum of critic over the 10 steps imagined by the predictor
  real total     = sum of critic over the 10 steps that really happen (physics -> encoder)
Verdicts per state (only where reality prefers B, i.e. real(B) < real(A)):
  BAD MONEY  : the learned imagination prefers A (imag(A) < imag(B)) -> it is misled
  SEARCH     : the learned imagination prefers B too -> A's CEM just didn't find B's plan
Run: PYTHONPATH=. python experiments/point_mass/plan_compare.py"""
import numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.planning.cem import CEM
from jepa.evaluation.reaching import make_tasks, REACHED
from experiments.point_mass.critic_hindsight import build
from experiments.point_mass.swap_imagination import TrueImagination

start, goal = make_tasks(200)
H = 10
count = {"reality prefers B": 0, "BAD MONEY": 0, "SEARCH": 0, "reality prefers A": 0, "n": 0}
pooled = {k: [] for k in ["imag A", "imag B", "real A", "real B", "into A", "into B", "size A", "size B"]}

for seed in [0, 1, 2, 3, 4]:
    world, agent, critic = build(seed, verbose=False)
    C = lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1)
    agent.planner = planA = CEM(cost=C)
    planB = CEM(cost=lambda z, g: C(z[:, 4:], g))
    torch.manual_seed(0)

    env = PointMassWorld()
    frames = env.reset(len(start), start=start)
    agent.reset(len(start)); agent.receive_goal(env.render(goal))
    for _ in range(40):
        agent.observe(frames)
        frames = env.respond(agent.plan())
    agent.observe(frames)
    final = env.true_state()
    d = np.linalg.norm(final[:, :2] - goal[:, :2], axis=1)
    pin = np.nonzero(((final[:, :2] <= 0) | (final[:, :2] >= 1)).any(1) & (d >= REACHED))[0]
    n = len(pin)
    ax = ((final[pin, :2] <= 0) | (final[pin, :2] >= 1)).argmax(1)
    side = np.where(final[pin, ax] >= 1, 1.0, -1.0)
    z0, zg, s0 = agent._z_now[pin].clone(), agent._z_goal[pin], final[pin].astype(np.float32)
    true_im = TrueImagination(world, agent.encoder)

    torch.manual_seed(1)
    planA(z0, zg, agent.predictor, agent.low, agent.high); pa = planA.last_plan.clone()
    torch.manual_seed(1)
    planB(torch.cat([torch.from_numpy(s0), z0], 1), zg, true_im, agent.low, agent.high); pb = planB.last_plan.clone()

    def imagined_total(plan):
        z, tot = z0, torch.zeros(n)
        with torch.no_grad():
            for h in range(H):
                z = agent.predictor(z, plan[:, h]); tot += C(z, zg)
        return tot.numpy()

    def real_total(plan):
        z, tot = torch.cat([torch.from_numpy(s0), z0], 1), torch.zeros(n)
        with torch.no_grad():
            for h in range(H):
                z = true_im(z, plan[:, h]); tot += C(z[:, 4:], zg)
        return tot.numpy()

    iA, iB, rA, rB = imagined_total(pa), imagined_total(pb), real_total(pa), real_total(pb)
    into = lambda p: (side * p[np.arange(n), 0, ax].numpy())          # first push, + = into the wall
    size = lambda p: p.norm(dim=2).sum(1).numpy()                      # total push size over the plan
    for k, v in [("imag A", iA), ("imag B", iB), ("real A", rA), ("real B", rB),
                 ("into A", into(pa)), ("into B", into(pb)), ("size A", size(pa)), ("size B", size(pb))]:
        pooled[k].extend(v.tolist())
    rb = rB < rA
    count["reality prefers B"] += rb.sum(); count["reality prefers A"] += (~rb).sum(); count["n"] += n
    count["BAD MONEY"] += (rb & (iA < iB)).sum(); count["SEARCH"] += (rb & (iB <= iA)).sum()
    print(f"  seed {seed}: {n} pinned | reality prefers B in {rb.sum()}: bad money {(rb & (iA < iB)).sum()}, "
          f"search {(rb & (iB <= iA)).sum()}")

P = {k: np.array(v) for k, v in pooled.items()}
print(f"\n{count['n']} pinned states, totals = critic summed over 10 steps (pushes-to-go x steps)")
print(f"  {'':10s} {'imagined total':>15s} {'real total':>11s} {'first push into wall':>21s} {'total push size':>16s}")
for p in "AB":
    print(f"  plan {p}    {P['imag ' + p].mean():15.1f} {P['real ' + p].mean():11.1f} "
          f"{P['into ' + p].mean():+21.2f} {P['size ' + p].mean():16.2f}")
print(f"\nreality prefers plan B in {count['reality prefers B']}/{count['n']}; of those:")
print(f"  BAD MONEY (learned imagination prefers A): {count['BAD MONEY']}")
print(f"  SEARCH    (learned imagination prefers B too, A's CEM missed it): {count['SEARCH']}")
