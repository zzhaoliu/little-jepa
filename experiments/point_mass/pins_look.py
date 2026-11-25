"""E14 (a look, not a fix): why do wall pins survive the hindsight critic (E13)?
For every pinned task, compare what the critic believes (pushes to go) at:
  pinned  = where the dot ended (on the wall, not within 0.05 of the goal)
  near    = 0.03 from the goal, toward the middle, still (a "close" state that is not pinned)
  goal    = at the goal, still (should be ~0)
If critic(pinned) > critic(near): the critic judges correctly -> the failure is in planning
(imagination). If critic(pinned) <= critic(near): the critic itself is fooled.
Then one push from the pinned spot: the planner's chosen push, imagined vs real outcome.
Run: PYTHONPATH=. python experiments/point_mass/pins_look.py"""
import numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.planning.cem import CEM
from jepa.evaluation.reaching import make_tasks, REACHED
from experiments.point_mass.critic_hindsight import build

start, goal = make_tasks(200)


def obs(world, prev, now, push):
    """Two true states + the push between them -> what the encoder sees."""
    f = torch.from_numpy(np.stack([world.render(prev), world.render(now)], 1))
    return f, torch.from_numpy(push.astype(np.float32))


for seed in [0, 1, 2]:
    world, agent, critic = build(seed, verbose=False)
    C = lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1)
    agent.planner = CEM(cost=C)
    torch.manual_seed(0)

    env = PointMassWorld()
    frames = env.reset(len(start), start=start)
    agent.reset(len(start)); agent.receive_goal(env.render(goal))
    for _ in range(40):
        agent.observe(frames); prev_state = env.true_state()
        frames = env.respond(agent.plan())
    final = env.true_state()
    d = np.linalg.norm(final[:, :2] - goal[:, :2], axis=1)
    pin = ((final[:, :2] <= 0) | (final[:, :2] >= 1)).any(1) & (d >= REACHED)
    idx = np.nonzero(pin)[0]
    print(f"\nseed {seed}: {len(idx)} pinned of 200")
    if len(idx) == 0:
        continue

    g = goal[idx]
    still_goal = g.copy()
    near = g.copy(); near[:, :2] += 0.03 * np.sign(0.5 - g[:, :2])     # toward the middle
    zero = np.zeros((len(idx), 2), np.float32)
    with torch.no_grad():
        zg = agent._z_goal[idx]
        z_pin = agent.encoder(*obs(world, prev_state[idx], final[idx], agent.last_push.numpy()[idx]))
        z_near = agent.encoder(*obs(world, near, near, zero))
        z_at = agent.encoder(*obs(world, still_goal, still_goal, zero))
        c_pin, c_near, c_at = C(z_pin, zg), C(z_near, zg), C(z_at, zg)
        # one more push from the pinned spot: imagined vs real
        push = agent.planner(z_pin, zg, agent.predictor, agent.low, agent.high)
        z_imag = agent.predictor(z_pin, push)
        s1 = final[idx].copy()
        for _ in range(world.ticks_per_act):
            s1 = world.step(s1, push.numpy())
        z_real = agent.encoder(*obs(world, final[idx], s1, push.numpy()))
        c_imag, c_real = C(z_imag, zg), C(z_real, zg)

    wall_d = np.minimum(g[:, :2], 1 - g[:, :2]).min(1)
    print(" task  goal-wall  miss   speed | critic: pinned  near  goal | push imagined -> real")
    for k, t in enumerate(idx):
        print(f" {t:4d}   {wall_d[k]:.3f}   {d[t]:.3f}  {np.linalg.norm(final[t, 2:]):.3f} |"
              f"         {c_pin[k]:5.2f}  {c_near[k]:5.2f}  {c_at[k]:4.2f} |"
              f"      {c_imag[k]:5.2f} -> {c_real[k]:5.2f}")
    print(f" critic says pinned is WORSE than near in {(c_pin > c_near).float().mean():.0%} of pins")
