"""E22 (a look): do the plans CEM PICKS go into gaps of the map? (E20 checked random plans only.)
Same setup as E21 (48 pinned states, 5 seeds). For plan A (found with learned imagination) and
plan B (found with true imagination), imagine each with the PREDICTOR and measure, per step:
  off-map = distance from the imagined z to the nearest of 50k real z, / the same for held-out
            real z (1 = looks real; >> 1 = in a gap of the map)
  drift   = distance between the imagined z and the real z of the same step (latent units)
Run: PYTHONPATH=. python experiments/point_mass/plan_offmap.py"""
import numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.planning.cem import CEM
from jepa.evaluation.reaching import make_tasks, REACHED
from experiments.point_mass.critic_hindsight import build
from experiments.point_mass.swap_imagination import TrueImagination

start, goal = make_tasks(200)
H = 10
rows = {p: {k: [[] for _ in range(H)] for k in ["offmap", "drift"]} for p in "AB"}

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
    z0, zg, s0 = agent._z_now[pin].clone(), agent._z_goal[pin], final[pin].astype(np.float32)
    true_im = TrueImagination(world, agent.encoder)
    torch.manual_seed(1); planA(z0, zg, agent.predictor, agent.low, agent.high)
    torch.manual_seed(1); planB(torch.cat([torch.from_numpy(s0), z0], 1), zg, true_im, agent.low, agent.high)

    # bank of real z, as E20
    bw = PointMassWorld(seed=100 + seed)
    sp, a0 = bw.sample_states(55000), bw.sample_actions(55000)
    s1 = sp
    for _ in range(bw.ticks_per_act):
        s1 = bw.step(s1, a0)
    with torch.no_grad():
        bank = torch.cat([agent.encoder(torch.from_numpy(np.stack([world.render(sp[i:i + 5000]),
                                                                   world.render(s1[i:i + 5000])], 1)),
                                        torch.from_numpy(a0[i:i + 5000].astype(np.float32)))
                          for i in range(0, 55000, 5000)])
    held, bank = bank[50000:], bank[:50000]
    nn = lambda z: torch.cdist(z, bank).min(1).values
    nn_real = nn(held).median().item()

    with torch.no_grad():
        for p, plan in [("A", planA.last_plan), ("B", planB.last_plan)]:
            z_im, zr = z0, torch.cat([torch.from_numpy(s0), z0], 1)
            for h in range(H):
                z_im = agent.predictor(z_im, plan[:, h])
                zr = true_im(zr, plan[:, h])
                rows[p]["offmap"][h].extend((nn(z_im) / nn_real).tolist())
                rows[p]["drift"][h].extend((z_im - zr[:, 4:]).norm(dim=1).tolist())
    print(f"  seed {seed}: {len(pin)} pinned")

print("\nmedian over the 48 pinned states (off-map: 1 = looks real)")
print(f"  {'h':>3s} | {'off-map A':>10s} {'off-map B':>10s} | {'drift A':>8s} {'drift B':>8s}")
for h in range(H):
    print(f"  {h + 1:3d} | {np.median(rows['A']['offmap'][h]):10.2f} {np.median(rows['B']['offmap'][h]):10.2f} |"
          f" {np.median(rows['A']['drift'][h]):8.2f} {np.median(rows['B']['drift'][h]):8.2f}")
