"""Evaluation: one fixed task set, many tasks, scored by TRUE distance, split by task type.

A task = (start, goal), both standing still. The same tasks every time (seed 123), so any
two configurations are compared on identical problems. See docs/experiments/ for the noise
warning: with 200 tasks a score still moves about ±3% by luck.
"""
import numpy as np
import torch
from jepa.worlds.point_mass import PointMassWorld

REACHED = 0.05      # true distance counted as "reached"
STILL = 0.05        # speed below this = "nearly still" (top speed is 0.5)
NEAR_WALL = 0.1     # goal within this of any wall = a "wall" task
LONG = 0.5          # start-goal distance above this = a "long" task


def make_tasks(n=200, seed=123, world_cls=None):
    """-> start (n, 4), goal (n, 4), both with v = 0. Fixed by seed. world_cls: default PointMassWorld."""
    w = (world_cls or PointMassWorld)(seed=seed)
    start, goal = w.sample_states(n), w.sample_states(n)
    start[:, 2:] = 0
    goal[:, 2:] = 0
    return start, goal


def run_episodes(agent, start, goal, max_steps=40, world_kwargs=None):
    """Story 2 for all tasks at once. agent: anything with reset/receive_goal/observe/arrived/plan.
    -> final true states (n, 4)."""
    env = PointMassWorld(**(world_kwargs or {}))
    frames = env.reset(len(start), start=start)
    if hasattr(agent, "attach"):                  # only the oracle: it may peek at the truth
        agent.attach(env, goal)
    agent.reset(len(start))
    agent.receive_goal(env.render(goal))
    for _ in range(max_steps):                    # third-party stop: out of steps
        agent.observe(frames)
        if agent.arrived().all():                 # own judgment
            break
        frames = env.respond(agent.plan())
    return env.true_state()


def score(final, start, goal):
    """-> dict of reached-rates: overall and by task type, plus counts."""
    d = np.linalg.norm(final[:, :2] - goal[:, :2], axis=1)
    hit = d < REACHED
    wall_goal = (np.minimum(goal[:, :2], 1 - goal[:, :2]) < NEAR_WALL).any(1)
    long_task = np.linalg.norm(start[:, :2] - goal[:, :2], axis=1) > LONG
    pinned = ((final[:, :2] <= 0) | (final[:, :2] >= 1)).any(1) & ~hit
    groups = {"all": np.ones_like(hit), "wall goal": wall_goal, "centre goal": ~wall_goal,
              "long": long_task, "short": ~long_task}
    out = {k: (hit[m].mean(), int(m.sum())) for k, m in groups.items()}
    out["pinned at wall (of all)"] = (pinned.mean(), len(hit))
    out["far miss > 0.3 (of all)"] = ((d > 0.3).mean(), len(hit))
    out["reached AND still (of all)"] = ((hit & (np.linalg.norm(final[:, 2:], axis=1) < STILL)).mean(), len(hit))
    # cross-table: task type x outcome (each row sums to 100%)
    far = d > 0.3
    outcome = {"reached": hit, "pinned": pinned & ~far, "far miss": far, "other miss": ~hit & ~pinned & ~far}
    rows = {"wall goal": wall_goal, "centre goal": ~wall_goal, "long": long_task, "short": ~long_task}
    out["_cross"] = {r: {c: (o[m].mean() if m.any() else 0.0) for c, o in outcome.items()} for r, m in rows.items()}
    return out


def report(name, scores):
    """scores: list of score() dicts (one per training seed) -> printed table, mean ± spread."""
    print(f"\n{name}  ({len(scores)} seed{'s' if len(scores) > 1 else ''})")
    for k in [k for k in scores[0] if not k.startswith("_")]:
        v = np.array([s[k][0] for s in scores]) * 100
        spread = f" ± {v.std():4.1f}" if len(v) > 1 else ""
        print(f"  {k:26s} {v.mean():5.1f}%{spread}   (n = {scores[0][k][1]})")
    cols = list(next(iter(scores[0]["_cross"].values())))
    print("  cross-table (row = task type, % of that row):")
    print("  " + " " * 14 + "".join(f"{c:>12s}" for c in cols))
    for r in scores[0]["_cross"]:
        vals = [np.mean([s["_cross"][r][c] for s in scores]) * 100 for c in cols]
        print(f"  {r:14s}" + "".join(f"{v:11.1f}%" for v in vals))


class OracleAgent:
    """Story 3 as an agent: same API, but sees the TRUE state and plans with TRUE physics."""

    def __init__(self, planner):
        self.planner = planner

    def attach(self, env, goal):
        self.env, self.goal = env, torch.from_numpy(goal)

    def reset(self, n):
        pass

    def receive_goal(self, goal_frame):
        pass                                      # goal comes from the true state instead

    def observe(self, frames):
        pass

    def arrived(self):
        return np.zeros(len(self.env.true_state()), dtype=bool)   # stops only by budget

    def plan(self):
        from jepa.models.predictors import OraclePredictor
        s = torch.from_numpy(self.env.true_state())
        return self.planner(s, self.goal, OraclePredictor(self.env),
                            torch.from_numpy(self.env.action_low), torch.from_numpy(self.env.action_high)).numpy()
