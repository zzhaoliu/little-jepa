"""E17 (a look): what does the agent DO in episodes that end pinned? 32x32, 5 seeds, E13 agent.
For each pinned episode, on the wall it ends on ("its wall"):
  first touch  = push number when it first touched its wall
  leaves       = times it left its wall again after the first touch
  into         = mean push component INTO its wall while on it (+1 = full push into the wall,
                 -1 = full push away, 0 = none / along the wall)
  along        = mean |push component ALONG its wall| while on it
  miss: normal / along = the final miss split into "away from the wall" and "along the wall"
Stories: (i) PRESS: never leaves again, pushes into the wall (into > 0.1)
         (ii) TRIES: leaves and comes back (leaves >= 1)
         (iii) IDLE: never leaves, no clear push either way (|into| <= 0.1)
Control: of the wall-goal tasks that were REACHED, how many touched a wall on the way?
Run: PYTHONPATH=. python experiments/point_mass/pins_episodes.py"""
import numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.planning.cem import CEM
from jepa.evaluation.reaching import make_tasks, REACHED, NEAR_WALL
from experiments.point_mass.critic_hindsight import build

start, goal = make_tasks(200)
wall_goal = (np.minimum(goal[:, :2], 1 - goal[:, :2]) < NEAR_WALL).any(1)
stories = {"(i) PRESS": 0, "(ii) TRIES": 0, "(iii) IDLE": 0}
ctrl_touch, ctrl_n = 0, 0

for seed in [0, 1, 2, 3, 4]:
    world, agent, critic = build(seed, verbose=False)
    agent.planner = CEM(cost=lambda zz, gg: critic(torch.cat([zz, gg], 1)).squeeze(1))
    torch.manual_seed(0)
    env = PointMassWorld()
    frames = env.reset(len(start), start=start)
    agent.reset(len(start)); agent.receive_goal(env.render(goal))
    S, P = [env.true_state()], []
    for _ in range(40):
        agent.observe(frames)
        push = agent.plan(); P.append(push)
        frames = env.respond(push); S.append(env.true_state())
    S, P = np.stack(S), np.stack(P)                       # (41, n, 4), (40, n, 2)
    final = S[-1]
    d = np.linalg.norm(final[:, :2] - goal[:, :2], axis=1)
    touch_any = ((S[:, :, :2] <= 0) | (S[:, :, :2] >= 1)).any((0, 2))
    ok = wall_goal & (d < REACHED)
    ctrl_touch += (touch_any & ok).sum(); ctrl_n += ok.sum()
    pinned = ((final[:, :2] <= 0) | (final[:, :2] >= 1)).any(1) & (d >= REACHED)

    print(f"\nseed {seed}: {pinned.sum()} pinned")
    print("  task first-touch leaves   into  along | miss normal  along | story")
    for t in np.nonzero(pinned)[0]:
        ax = int(np.argmax((final[t, :2] <= 0) | (final[t, :2] >= 1)))   # axis of its wall
        side = 1.0 if final[t, ax] >= 1 else -1.0                          # +1: wall at 1, -1: wall at 0
        on = (S[:, t, ax] >= 1) if side > 0 else (S[:, t, ax] <= 0)        # (41,) on its wall after push k
        first = int(np.argmax(on))
        leaves = int((on[first:-1] & ~on[first + 1:]).sum())
        on_push = on[:-1]                                                  # pushes chosen while on the wall
        into = (side * P[on_push, t, ax]).mean() if on_push.any() else 0.0
        along = np.abs(P[on_push, t, 1 - ax]).mean() if on_push.any() else 0.0
        m_norm = abs(final[t, ax] - goal[t, ax]); m_along = abs(final[t, 1 - ax] - goal[t, 1 - ax])
        story = "(ii) TRIES" if leaves else ("(i) PRESS" if into > 0.1 else "(iii) IDLE")
        stories[story] += 1
        print(f"  {t:4d} {first:6d} {leaves:7d}  {into:+.2f}  {along:.2f} |   {m_norm:.3f}  {m_along:.3f} | {story}")

print(f"\nall seeds: {sum(stories.values())} pinned episodes: " + ", ".join(f"{k} {v}" for k, v in stories.items()))
print(f"control: reached wall-goal tasks that touched a wall on the way: {ctrl_touch}/{ctrl_n}")
