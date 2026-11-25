"""E42: where does longer world-model training stop paying, and does the learning rate matter?
Two-Room round 0, 5 seeds. BASE = E41 STEPS4 (JEPA 12k steps, lr 1e-3; reused from out/e41_*).
One change each:  S24 (24k steps), S48 (48k steps), LR3e-4 (12k, lr 3e-4), LR3e-3 (12k, lr 3e-3).
Each world model gets a learning curve (jepa/tools/diagnostics.py, held-out records, 24 checkpoints),
its own TD rest-recipe critic (same walks, 20k steps), and the 200 Two-Room tasks.
Rules (docs/experiments/, E42, set before running), mean over 5 seeds:
  24k PAYS   S24 reached >= BASE + 2 AND higher in >= 4 of 5 seeds
  48k PAYS   S48 reached >= S24 + 2 AND higher in >= 4 of 5 seeds
  LR MATTERS either LR variant differs from BASE by >= 3 points reached (either way)
Look: does the curve's verdict (STILL IMPROVING / PLATEAU) agree with whether the task still gains?
Run one seed:  PYTHONPATH=. python experiments/two_room/training_length.py SEED   (out/e42_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/two_room/training_length.py summary"""
import sys, json, time, numpy as np, torch
torch.set_num_threads(1)
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.planning.critics import train_td
from jepa.tools.diagnostics import WorldModelReport
from experiments.two_room.two_room_r0 import TR, tr_start, tr_goal
from experiments.two_room.swap_near_miss import classify
from experiments.two_room.predictor_near_goal import play_and_measure, probe
from experiments.two_room.failure_analysis import OUTCOMES

VARIANTS = {"S24": dict(steps=24000), "S48": dict(steps=48000), "LR3e-4": dict(lr=3e-4), "LR3e-3": dict(lr=3e-3)}


def one_seed(seed):
    hf, hp, _ = data_maker(TR(seed=777), 5000)                       # held out, never trained on
    res = {}
    for name, kw in VARIANTS.items():
        t = time.time()
        steps, lr = kw.get("steps", 12000), kw.get("lr", 1e-3)
        torch.manual_seed(seed)
        world = TR(seed=seed)
        frames, pushes, _ = data_maker(world, 30000)
        agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, lr=lr, arrive_dist=0.0)
        rep = WorldModelReport(agent, hf, hp, every=steps // 24)
        agent.train(batches(frames, pushes, batch_size=256), steps=steps, verbose=False, on_step=rep.on_step, log=rep.log)
        curve = rep.finish(f"out/e42_curve_seed{seed}_{name}.png" if seed == 0 else None, f"E42 {name}, seed {seed}")
        walks = walks_with_rests(world, 3000)
        critic = train_td(world, agent.encoder, agent.predictor, walks, seed, verbose=False)
        read, _ = probe(agent)
        final, m = play_and_measure(agent, critic, read)
        o = classify(final, tr_goal)
        r = {k: float((o == k).mean()) for k in OUTCOMES}
        r.update(reached=r["SUCCESS"] + r["NOT SETTLED"], near_goal_fail=r["NEAR MISS"] + r["NOT SETTLED"],
                 err10_near=m["near goal"]["err10"], curve=curve, time=time.time() - t)
        res[name] = r
        print(f"seed {seed} {name:6s}: reached {r['reached']:.1%} success {r['SUCCESS']:.1%} near-goal fails {r['near_goal_fail']:.1%} "
              f"| err10 near {r['err10_near']:.3f} | curve gap {curve['gap']:.2f} "
              f"({r['time']:.0f}s)", flush=True)
    json.dump(res, open(f"out/e42_seed{seed}.json", "w"))


def summary():
    R = [json.load(open(f"out/e42_seed{s}.json")) for s in range(5)]
    B = [json.load(open(f"out/e41_seed{s}.json"))["STEPS4"] for s in range(5)]
    rows = {"BASE 12k": B, **{k: [r[k] for r in R] for k in VARIANTS}}
    g = lambda L, f: np.array([x[f] for x in L]) * 100
    print("E42 SUMMARY (mean over 5 seeds, % of 200 tests)")
    print(f"  {'variant':9s}{'reached':>9s}{'success':>9s}{'near-goal':>11s}{'inner pin':>11s}{'err10 near':>12s}{'curve verdicts':>30s}")
    for k, L in rows.items():
        cv = " ".join(x["curve"]["verdict"][:5] for x in L) if "curve" in L[0] else "(E41)"
        e10 = np.mean([x["err10_near"] if "err10_near" in x else x["err"]["near goal"]["err10"] for x in L])
        print(f"  {k:9s}{g(L, 'reached').mean():9.1f}{g(L, 'SUCCESS').mean():9.1f}{g(L, 'near_goal_fail').mean():11.1f}"
              f"{g(L, 'INNER-WALL PIN').mean():11.1f}{e10:12.3f}{cv:>30s}")
    print("\n  per seed reached:")
    for k, L in rows.items():
        print(f"    {k:9s} " + " / ".join(f"{v:.1f}" for v in g(L, 'reached')))
    b, s24, s48 = g(B, "reached"), g(rows["S24"], "reached"), g(rows["S48"], "reached")
    print(f"\n  24k PAYS: {s24.mean() - b.mean():+.1f} (need >= +2), higher in {int((s24 > b).sum())}/5 -> "
          f"{'YES' if s24.mean() - b.mean() >= 2 and (s24 > b).sum() >= 4 else 'NO'}")
    print(f"  48k PAYS: {s48.mean() - s24.mean():+.1f} vs S24 (need >= +2), higher in {int((s48 > s24).sum())}/5 -> "
          f"{'YES' if s48.mean() - s24.mean() >= 2 and (s48 > s24).sum() >= 4 else 'NO'}")
    d = {k: g(rows[k], "reached").mean() - b.mean() for k in ["LR3e-4", "LR3e-3"]}
    print(f"  LR MATTERS: LR3e-4 {d['LR3e-4']:+.1f}, LR3e-3 {d['LR3e-3']:+.1f} (either |.| >= 3) -> "
          f"{'YES' if max(abs(v) for v in d.values()) >= 3 else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
