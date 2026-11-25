"""E32: Two-Room, learn from my own episodes (E26 loop), 3 rounds, world model only, 5 seeds.

Round 0 = E30 N100 (newborn, 30k random Two-Room records, TD critic on 3000 walks). Each round r:
  SELF:    the round r-1 agent plays 200 training tasks (seed 1000 + r), 40 pushes each; the
           episodes are cut into records (3 frames, 2 pushes) and added to the pool.
  CONTROL: the same number of RANDOM Two-Room records added instead (world seed 100 * seed + r).
  Both: JEPA (encoder AND predictor, jointly) retrained from scratch on the pool (same seed,
  3000 steps); TD critic retrained on the new map on the SAME walks (only the world model's data
  changes).
Rules (docs/experiments/, E32, set before running), at round 3, mean over 5 seeds:
  OWN DATA HELPS   SELF - CONTROL >= +5 points reached AND SELF > CONTROL in >= 4 of 5 seeds
  CLOSES THE GAP   SELF >= 90% reached
  SAME ROOM FIXED  SELF same room >= 90%
Run one seed:  PYTHONPATH=. python experiments/two_room/two_room_self.py SEED   (out/e32_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/two_room/two_room_self.py summary"""
import sys, json, time, numpy as np, torch
torch.set_num_threads(1)                                   # 5 seeds run as parallel processes
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.evaluation.reaching import make_tasks
from jepa.planning.critics import train_td
from experiments.point_mass.self_data import run
from experiments.two_room.two_room_r0 import TR, episodes, summarize, tr_start, tr_goal

ROUNDS, REST = 3, 3


def train(seed, world, frames, pushes, walks):
    """JEPA from scratch on the pool, then the TD critic on its map (same walks). -> agent, critic."""
    torch.manual_seed(seed)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    return agent, train_td(world, agent.encoder, agent.predictor, walks, seed, verbose=False)


def side_change(states):
    """states (n, T, 4) -> fraction of 3-frame records [k, k+1, k+2] whose dot changes side."""
    left = states[:, :, 0] < TR.WALL_X
    ch = (left[:, :-2] != left[:, 1:-1]) | (left[:, 1:-1] != left[:, 2:])
    return float(ch.mean())


def evaluate(agent, critic):
    r = summarize(episodes(agent, critic, tr_start, tr_goal, TR))
    r.pop("_per_task")                                     # E30 kept them; not needed here
    return r


def one_seed(seed):
    t0 = time.time(); res = {}
    torch.manual_seed(seed)                                # round 0 = E30 N100, exactly
    world = TR(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    walks = walks_with_rests(world, 3000)
    critic = train_td(world, agent.encoder, agent.predictor, walks, seed, verbose=False)
    res["round 0"] = evaluate(agent, critic)
    print(f"seed {seed} round 0: reached {res['round 0']['reached']:.1%} (E30 N100: 77.5 / 65.0 / 82.0 / 87.0 / 73.5)", flush=True)
    br = {b: dict(agent=agent, critic=critic, f=frames, p=pushes) for b in ["self", "control"]}
    for r in range(1, ROUNDS + 1):
        tr_s, tr_g = make_tasks(200, seed=1000 + r, world_cls=TR)
        for b, x in br.items():
            t = time.time()
            o = run(x["agent"], x["critic"], tr_s, tr_g, world, record=True, rest=REST)
            n_new = len(o["frames"])
            if b == "self":
                f_new, p_new = o["frames"], o["pushes"]
                cover = side_change(o["episode"][0][:, :41])   # the 40 planned pushes only
            else:
                f_new, p_new, s_new = data_maker(TR(seed=100 * seed + r), n_new)
                cover = side_change(s_new)
            x["f"] = np.concatenate([x["f"], f_new]); x["p"] = np.concatenate([x["p"], p_new])
            x["agent"], x["critic"] = train(seed, world, x["f"], x["p"], walks)
            name = f"{b} r{r}"
            res[name] = evaluate(x["agent"], x["critic"])
            res[name]["new_records_change_side"] = cover
            res[name]["pool"] = len(x["f"])
            q = res[name]
            print(f"seed {seed} {name}: reached {q['reached']:.1%} | same {q['same room']:.1%} door {q['door straight']:.1%} "
                  f"detour {q['detour']:.1%} | inner pins {q['inner_pin']:.1%} outer {q['outer_pin']:.1%} | "
                  f"new records changing side {cover:.1%} | pool {q['pool']} ({time.time() - t:.0f}s)", flush=True)
    json.dump(res, open(f"out/e32_seed{seed}.json", "w"))
    print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)


def summary():
    R = [json.load(open(f"out/e32_seed{s}.json")) for s in range(5)]
    cols = ["reached", "still", "same room", "door straight", "detour", "path 0-0.3", "path 0.3-0.6",
            "path 0.6-0.9", "path 0.9+", "inner_pin", "outer_pin"]
    m = lambda k, c: np.mean([r[k][c] for r in R]) * 100
    print("E32 SUMMARY (mean over 5 seeds, %; Two-Room tasks: same room 102, door straight 21, detour 77)")
    print(f"{'':11s}" + "".join(f"{c[:13]:>14s}" for c in cols) + f"{'side-change':>13s}")
    keys = ["round 0"] + [f"{b} r{r}" for r in range(1, ROUNDS + 1) for b in ["self", "control"]]
    for k in keys:
        cov = f"{m(k, 'new_records_change_side'):13.1f}" if k != "round 0" else f"{'(3.1)':>13s}"
        print(f"{k:11s}" + "".join(f"{m(k, c):14.1f}" for c in cols) + cov)
    print("\nper seed reached:")
    for k in keys:
        print(f"  {k:11s} " + " / ".join(f"{r[k]['reached'] * 100:.1f}" for r in R))
    print("\nfailure detectors AUROC (shortfall / final value), mean over seeds:")
    for k in keys:
        f = lambda d: np.mean([r[k][f"auroc {d}"] for r in R if r[k][f"auroc {d}"] is not None])
        print(f"  {k:11s} {f('shortfall'):.2f} / {f('v_final'):.2f}")
    s3 = np.array([r["self r3"]["reached"] for r in R]) * 100
    c3 = np.array([r["control r3"]["reached"] for r in R]) * 100
    gap, won = s3.mean() - c3.mean(), int((s3 > c3).sum())
    print(f"\nOWN DATA HELPS: SELF r3 - CONTROL r3 = {gap:+.1f} points (need >= +5), SELF > CONTROL in {won}/5 "
          f"(need >= 4) -> {'YES' if gap >= 5 and won >= 4 else 'NO'}")
    print(f"CLOSES THE GAP: SELF r3 reached {s3.mean():.1f}% (need >= 90) -> {'YES' if s3.mean() >= 90 else 'NO'}")
    sr = m("self r3", "same room")
    print(f"SAME ROOM FIXED: SELF r3 same room {sr:.1f}% (need >= 90) -> {'YES' if sr >= 90 else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
