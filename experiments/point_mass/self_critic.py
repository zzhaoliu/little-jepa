"""E27: the CRITIC also learns from my own episodes (option iii: each practice episode ends with
3 rest pushes, so its end is still by construction), 32x32, 5 seeds.

Baseline = E26's self loop (world model retrained on own episodes; critic on exploration walks
only). One change: the critic's data.
Per seed, both branches start from the same round-0 (E13) agent:
  A (= E26 self): critic retrained each round on the exploration walks only.
  B (E27):        critic retrained each round on the walks + ALL own practice episodes so far.
                  Each episode = 40 planned pushes + 3 zero pushes; the moment after the rests is
                  a goal moment (still, known from my own pushes, no threshold); labels j - i for
                  every earlier moment of that episode. Half of every critic batch is drawn from
                  the own episodes (only 200 goal moments per round vs ~12,700 in the walks).
  Everything else as E26: practice tasks seed 1000 + r, world model retrained from scratch on
  random + own records (the 40 planned pushes only, rests excluded), 200 eval tasks.
Extra readout (not a decision): of the tasks REACHED but NOT still at the end, how many are
LATE (first within 0.05 only in the last 5 pushes: the budget) vs WOBBLE (arrived earlier but
moving at the end: the planner/critic doesn't settle).
Drop rule (set before running): keep B only if at round 3 wall-goal pins are >= 2 points lower
than A on average AND lower in >= 4 of 5 seeds. Otherwise: the critic's data is not the
remaining cause; close the pin question (the rest is the search).
Run: PYTHONPATH=. python experiments/point_mass/self_critic.py"""
import time, numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.data.random_walks import batches
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.evaluation.reaching import make_tasks, score, report
from experiments.point_mass.critic_hindsight import build, train_critic
from experiments.point_mass.self_data import run, eval_start, eval_goal, wall_goal

ROUNDS, REST = 3, 3


def retrain(seed, world, frames, pushes, walks, episodes):
    torch.manual_seed(seed)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high,
                  arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    return agent, train_critic(world, agent.encoder, walks, seed, verbose=False, extra=episodes)


def evaluate(agent, critic, world, tag, seed, rows):
    o = run(agent, critic, eval_start, eval_goal, world, measure=True)
    s = score(o["final"], eval_start, eval_goal)
    f = o["final"]; d = np.linalg.norm(f[:, :2] - eval_goal[:, :2], axis=1)
    pinned = ((f[:, :2] <= 0) | (f[:, :2] >= 1)).any(1) & (d >= 0.05)
    moving = (d < 0.05) & (np.linalg.norm(f[:, 2:], axis=1) >= 0.05)        # reached, not still
    first = np.where((o["dist"] < 0.05).any(0), (o["dist"] < 0.05).argmax(0), 99)
    s["_wall_pins"] = pinned[wall_goal].mean()
    s["_late"], s["_wobble"] = (moving & (first >= 35)).mean(), (moving & (first < 35)).mean()
    s["_flat_wall"] = o["flat"][o["wall"]].mean()
    rows.setdefault(tag, []).append(s)
    print(f"  seed {seed} {tag:8s} reached {s['all'][0]:5.1%}  still {s['reached AND still (of all)'][0]:5.1%}  "
          f"wall-goal pins {s['_wall_pins']:5.1%}  reached-but-moving: late {s['_late']:4.1%} "
          f"wobble {s['_wobble']:4.1%}  flattery wall {s['_flat_wall']:+.2f}", flush=True)


if __name__ == "__main__":
    rows = {}
    for seed in [0, 1, 2, 3, 4]:
        t = time.time(); keep = {}
        world, agent0, critic0 = build(seed, verbose=False, keep=keep)
        evaluate(agent0, critic0, world, "round 0", seed, rows)
        br = {b: dict(agent=agent0, critic=critic0, f=keep["frames"], p=keep["pushes"], eps=None) for b in "AB"}
        for r in range(1, ROUNDS + 1):
            tr_start, tr_goal = make_tasks(200, seed=1000 + r)
            for b, x in br.items():
                o = run(x["agent"], x["critic"], tr_start, tr_goal, world, record=True, rest=REST)
                x["f"] = np.concatenate([x["f"], o["frames"]]); x["p"] = np.concatenate([x["p"], o["pushes"]])
                e = o["episode"]
                x["eps"] = e if x["eps"] is None else tuple(np.concatenate([u, v]) for u, v in zip(x["eps"], e))
                x["agent"], x["critic"] = retrain(seed, world, x["f"], x["p"], keep["walks"],
                                                  x["eps"] if b == "B" else None)
                evaluate(x["agent"], x["critic"], world, f"{b} r{r}", seed, rows)
        print(f"  seed {seed} done ({time.time() - t:.0f}s)", flush=True)

    print("\nSUMMARY (mean over seeds; wall-goal pins = % of the 70 wall goals; others % of all 200)")
    print(f"  {'branch':8s} {'reached':>8s} {'still':>7s} {'wall-goal pins':>15s} {'per seed':>32s} "
          f"{'late':>6s} {'wobble':>7s} {'flat wall':>10s}")
    for tag, ss in rows.items():
        wp = np.array([s["_wall_pins"] for s in ss]) * 100
        m = lambda k: np.mean([s[k] for s in ss]) * 100
        print(f"  {tag:8s} {np.mean([s['all'][0] for s in ss]) * 100:7.1f}% "
              f"{np.mean([s['reached AND still (of all)'][0] for s in ss]) * 100:6.1f}% {wp.mean():8.1f} ± {wp.std():4.1f}  "
              f"{' / '.join(f'{v:4.1f}' for v in wp):>32s} {m('_late'):5.1f}% {m('_wobble'):6.1f}% "
              f"{np.mean([s['_flat_wall'] for s in ss]):+10.2f}")
    a = np.array([s["_wall_pins"] for s in rows[f"A r{ROUNDS}"]]) * 100
    b = np.array([s["_wall_pins"] for s in rows[f"B r{ROUNDS}"]]) * 100
    ok = np.mean(a - b) >= 2 and (b < a).sum() >= 4
    print(f"\nDROP RULE: round {ROUNDS} B vs A: mean drop {np.mean(a - b):+.1f} points (need >= 2), "
          f"lower in {(b < a).sum()} of 5 seeds (need >= 4) -> {'KEEP' if ok else 'DROP'}")
    for tag in [f"A r{ROUNDS}", f"B r{ROUNDS}"]:
        report(tag, rows[tag])
