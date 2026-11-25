"""E19: swap test at the pinned states. Same critic, same CEM, only the IMAGINATION differs.
  (A) learned:  the predictor imagines z, push after push (10 pushes ahead).
  (B) true:     the world's own physics imagines the true state, push after push; each
                imagined step is rendered as (previous imagined frame, new frame) + the push,
                encoded by the SAME encoder, and scored by the SAME critic.
Pinned states = where E13's agent ends pinned after 40 pushes (as E17), 32x32, 5 seeds.
1. First decision there: does each planner push INTO the wall (+) or OUT (-)?
2. Rescue: from the pinned state, 10 more real pushes planned by A or by B. Reached?
Run: PYTHONPATH=. python experiments/point_mass/swap_imagination.py"""
import numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.planning.cem import CEM
from jepa.evaluation.reaching import make_tasks, REACHED
from experiments.point_mass.critic_hindsight import build

start, goal = make_tasks(200)


class TrueImagination:
    """Looks like a predictor. Its "z" = [true state (4) | encoding of the latest step (D)].
    Next = real physics; the encoding is made from the two imagined frames + the push."""

    def __init__(self, world, encoder):
        self.world, self.encoder = world, encoder

    def __call__(self, z, push):
        s, a = z[:, :4].numpy(), push.numpy()
        s1 = s
        for _ in range(self.world.ticks_per_act):
            s1 = self.world.step(s1, a)
        f = torch.from_numpy(np.stack([self.world.render(s), self.world.render(s1)], 1))
        return torch.cat([torch.from_numpy(s1.astype(np.float32)), self.encoder(f, push)], 1)


if __name__ == "__main__":
    tot = {"A": [0, 0, 0], "B": [0, 0, 0]}          # [pushes into the wall, rescued, n]
    for seed in [0, 1, 2, 3, 4]:
        world, agent, critic = build(seed, verbose=False)
        C = lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1)
        planA = CEM(cost=C)
        planB = CEM(cost=lambda z, g: C(z[:, 4:], g))
        agent.planner = planA
        torch.manual_seed(0)

        # 1. E13 episodes; find where they end pinned
        env = PointMassWorld()
        frames = env.reset(len(start), start=start)
        agent.reset(len(start)); agent.receive_goal(env.render(goal))
        for _ in range(40):
            agent.observe(frames); prev = env.true_state()
            frames = env.respond(agent.plan())
        agent.observe(frames)
        final = env.true_state()
        d = np.linalg.norm(final[:, :2] - goal[:, :2], axis=1)
        pin = np.nonzero(((final[:, :2] <= 0) | (final[:, :2] >= 1)).any(1) & (d >= REACHED))[0]
        ax = ((final[pin, :2] <= 0) | (final[pin, :2] >= 1)).argmax(1)
        side = np.where(final[pin, ax] >= 1, 1.0, -1.0)

        # 2. first decision at the pinned state, and 3. a 10-push rescue, for A and for B
        for name in ["A", "B"]:
            z0 = agent._z_now[pin].clone()                                   # continue from the pinned state
            z_goal = agent._z_goal[pin]
            sub = {"z": z0, "s": final[pin].copy()}
            imagine = agent.predictor if name == "A" else TrueImagination(world, agent.encoder)
            planner = planA if name == "A" else planB
            torch.manual_seed(1)
            for k in range(10):
                zin = sub["z"] if name == "A" else torch.cat([torch.from_numpy(sub["s"].astype(np.float32)), sub["z"]], 1)
                push = planner(zin, z_goal, imagine, agent.low, agent.high).numpy()
                if k == 0:
                    into = side * push[np.arange(len(pin)), ax]
                s_before = s_after = sub["s"]                                # real step (sim face)
                for _ in range(world.ticks_per_act):
                    s_after = world.step(s_after, push)
                f = torch.from_numpy(np.stack([world.render(s_before), world.render(s_after)], 1))
                with torch.no_grad():
                    sub["z"] = agent.encoder(f, torch.from_numpy(push))
                sub["s"] = s_after
            rescued = np.linalg.norm(sub["s"][:, :2] - goal[pin, :2], axis=1) < REACHED
            tot[name][0] += (into > 0).sum(); tot[name][1] += rescued.sum(); tot[name][2] += len(pin)
            print(f"  seed {seed} {name}: {len(pin)} pinned | first push INTO the wall: {(into > 0).sum()}"
                  f" (mean into {into.mean():+.2f}) | rescued in 10 pushes: {rescued.sum()}")

    for name, label in [("A", "learned imagination"), ("B", "true imagination   ")]:
        i, r, n = tot[name]
        print(f"\n{label} + same critic: first push into the wall {i}/{n}, rescued {r}/{n}")
