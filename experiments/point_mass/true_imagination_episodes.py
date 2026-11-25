"""E25: full episodes planned with TRUE imagination + the same critic, wall-goal tasks, 5 seeds.
E19 tested RESCUE from an already pinned state. This tests whether true imagination AVOIDS
getting pinned in a normal 40-push episode (rule 3: the condition where the failure arises).
Same E13 agent (32x32, one-step training, hindsight critic, no self-stop). Two planners on the
SAME 70 wall-goal tasks, same seeds:
  A = learned imagination (the normal agent)
  B = true imagination: physics imagines, each step rendered (previous, new frame) + push,
      encoded by the same encoder, scored by the same critic (diagnostic, not a fair agent)
If B still pins ~11% of wall goals: imagination is NOT the cause of the floor.
Run: PYTHONPATH=. python experiments/point_mass/true_imagination_episodes.py"""
import time, numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.planning.cem import CEM
from jepa.evaluation.reaching import make_tasks, score, report, NEAR_WALL
from experiments.point_mass.critic_hindsight import build
from experiments.point_mass.swap_imagination import TrueImagination

start, goal = make_tasks(200)
wall = (np.minimum(goal[:, :2], 1 - goal[:, :2]) < NEAR_WALL).any(1)
start, goal = start[wall], goal[wall]                     # the 70 wall-goal tasks
rows = {"A": [], "B": []}

for seed in [0, 1, 2, 3, 4]:
    t = time.time()
    world, agent, critic = build(seed, verbose=False)
    C = lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1)
    true_im = TrueImagination(world, agent.encoder)
    for name in "AB":
        planner = CEM(cost=C) if name == "A" else CEM(cost=lambda z, g: C(z[:, 4:], g))
        torch.manual_seed(0)
        env = PointMassWorld()
        frames = env.reset(len(start), start=start)
        agent.reset(len(start)); agent.receive_goal(env.render(goal))
        for _ in range(40):
            agent.observe(frames)
            with torch.no_grad():
                if name == "A":
                    push = planner(agent._z_now, agent._z_goal, agent.predictor, agent.low, agent.high)
                else:
                    zin = torch.cat([torch.from_numpy(env.true_state().astype(np.float32)), agent._z_now], 1)
                    push = planner(zin, agent._z_goal, true_im, agent.low, agent.high)
            agent.last_push = push
            frames = env.respond(push.numpy())
        s = score(env.true_state(), start, goal); rows[name].append(s)
        print(f"  seed {seed} {name}: reached {s['all'][0]:.1%}, pinned {s['pinned at wall (of all)'][0]:.1%}"
              f" (of 70 wall goals)  ({time.time() - t:.0f}s)")
report("A: learned imagination, 70 wall goals", rows["A"])
report("B: TRUE imagination, same critic, 70 wall goals", rows["B"])
