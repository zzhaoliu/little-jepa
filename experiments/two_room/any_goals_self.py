"""E35: recipe A (any-moment goals) + own episodes in the critic's data. Two-Room, E32 loop, 3 rounds.

Round 0 = E34's A agent (E30 N100 world model + TD critic, goals="any", on the walks).
Each round r = 1..3, per branch: the round r-1 agent plays 200 training tasks (seed 1000 + r);
its records join the world-model pool and JEPA is retrained from scratch (both branches, as E32).
  A-walks: the critic (goals="any") learns from the walks only.
  A-own:   the critic (goals="any") learns from the walks + ALL own practice episodes so far
           (40 planned pushes + 3 rests; half of each batch, as E29 B).
Rules (docs/experiments/, E35, set before running), round 3, mean over 5 seeds:
  NO COLLAPSE        A-own reached >= A-walks reached - 5 AND no A-own seed < 70%
  HELP STILL         A-own still >= A-walks still + 5 AND higher in >= 4 of 5 seeds
  VALUES HONEST      A-own |gap(0.3) - gap(0)| < 0.5 push (E34's value states and truth)
Reference (not rerun): E32 self r3, rest recipe, walks only: 92.8 reached, 87.2 still.
Run one seed:  PYTHONPATH=. python experiments/two_room/any_goals_self.py SEED   (out/e35_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/two_room/any_goals_self.py summary"""
import sys, json, time, numpy as np, torch
torch.set_num_threads(1)
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.evaluation.reaching import make_tasks
from jepa.planning.critics import train_td, encode_goals
from experiments.point_mass.self_data import run
from experiments.two_room.two_room_r0 import TR, episodes, summarize, tr_start, tr_goal
from experiments.two_room.rest_bias import value_states, BINS
from experiments.two_room.any_goals import critic_values

ROUNDS, REST = 3, 3
E32_REF = {"reached": 92.8, "still": 87.2}


def new_agent(seed, world, frames, pushes):
    torch.manual_seed(seed)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    return agent


def loiter_value(world, agent, critic, eps):
    """Mean critic value on own-episode moments already within 0.05 of where the episode ends,
    the goal posed as a task goal would be (end frame twice, zero push)."""
    st, ac = eps
    z, zg, _, _ = encode_goals(world, agent.encoder, st, ac)            # zg = still format
    n, T = ac.shape[:2]
    near = np.linalg.norm(st[:, 1:, :2] - st[:, -1:, :2], axis=2) < 0.05
    with torch.no_grad():
        v = critic(torch.cat([z.reshape(-1, 16), zg[:, -1:].expand(-1, T, -1).reshape(-1, 16)], 1)).reshape(n, T).numpy()
    return float(v[near].mean())


def evaluate(agent, critic, vs):
    r = summarize(episodes(agent, critic, tr_start, tr_goal, TR)); r.pop("_per_task")
    V = critic_values(agent, critic, *vs[:3])
    r["V"] = {f"{c}": V[vs[3] == i].tolist() for i, c in enumerate(BINS)}
    return r


def one_seed(seed):
    t0 = time.time(); res = {}
    torch.manual_seed(seed)                                            # = E30 N100 / E34
    world = TR(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = new_agent(seed, world, frames, pushes)
    walks = walks_with_rests(world, 3000)
    vs = value_states(world_cls=TR)
    critic = train_td(world, agent.encoder, agent.predictor, walks, seed, verbose=False, goals="any")
    res["round 0"] = evaluate(agent, critic, vs)
    print(f"seed {seed} round 0: reached {res['round 0']['reached']:.1%} still {res['round 0']['still']:.1%} "
          f"(E34 A: 81.0 / 71.5 / 79.0 / 85.0 / 73.5)", flush=True)
    br = {b: dict(agent=agent, critic=critic, f=frames, p=pushes, eps=None) for b in ["A-walks", "A-own"]}
    for r in range(1, ROUNDS + 1):
        tr_s, tr_g = make_tasks(200, seed=1000 + r, world_cls=TR)
        for b, x in br.items():
            t = time.time()
            o = run(x["agent"], x["critic"], tr_s, tr_g, world, record=True, rest=REST)
            x["f"] = np.concatenate([x["f"], o["frames"]]); x["p"] = np.concatenate([x["p"], o["pushes"]])
            e = o["episode"]
            x["eps"] = e if x["eps"] is None else tuple(np.concatenate([u, v]) for u, v in zip(x["eps"], e))
            x["agent"] = new_agent(seed, world, x["f"], x["p"])
            x["critic"] = train_td(world, x["agent"].encoder, x["agent"].predictor, walks, seed, verbose=False,
                                   goals="any", extra=x["eps"] if b == "A-own" else None)
            name = f"{b} r{r}"
            q = res[name] = evaluate(x["agent"], x["critic"], vs)
            q["loiter_value"] = loiter_value(world, x["agent"], x["critic"], e)
            print(f"seed {seed} {name}: reached {q['reached']:.1%} still {q['still']:.1%} | same {q['same room']:.1%} "
                  f"door {q['door straight']:.1%} detour {q['detour']:.1%} | inner pins {q['inner_pin']:.1%} | "
                  f"loiter {q['loiter_value']:.2f} | V by speed " + " / ".join(f"{np.mean(q['V'][f'{c}']):.2f}" for c in BINS)
                  + f" ({time.time() - t:.0f}s)", flush=True)
    json.dump(res, open(f"out/e35_seed{seed}.json", "w"))
    print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)


def summary():
    T = json.load(open("out/e34_truth.json")); R = [json.load(open(f"out/e35_seed{s}.json")) for s in range(5)]
    cols = ["reached", "still", "same room", "door straight", "detour", "inner_pin", "outer_pin"]
    keys = ["round 0"] + [f"{b} r{r}" for r in range(1, ROUNDS + 1) for b in ["A-walks", "A-own"]]
    m = lambda k, c: np.mean([r[k][c] for r in R]) * 100

    def extra(k):
        g = {c: np.mean([np.mean(np.array(r[k]["V"][f"{c}"]) - np.array(T[f"{c}"])) for r in R]) for c in BINS}
        return g[0.3] - g[0.0], g[0.0]
    print("E35 SUMMARY (mean over 5 seeds, %)")
    print(f"{'':12s}" + "".join(f"{c[:13]:>14s}" for c in cols) + f"{'gap(0)':>9s}{'extra .3':>10s}{'loiter':>8s}")
    for k in keys:
        e, g0 = extra(k)
        lo = f"{np.mean([r[k]['loiter_value'] for r in R]):8.2f}" if "loiter_value" in R[0][k] else f"{'':8s}"
        print(f"{k:12s}" + "".join(f"{m(k, c):14.1f}" for c in cols) + f"{g0:9.2f}{e:+10.2f}" + lo)
    print("\nper seed reached | still:")
    for k in keys:
        print(f"  {k:12s} " + " / ".join(f"{r[k]['reached'] * 100:.1f}" for r in R) + "  |  "
              + " / ".join(f"{r[k]['still'] * 100:.1f}" for r in R))
    print(f"\nreference E32 self r3 (rest recipe, walks only): reached {E32_REF['reached']}, still {E32_REF['still']}")
    ow = np.array([r["A-own r3"]["reached"] for r in R]) * 100; wa = np.array([r["A-walks r3"]["reached"] for r in R]) * 100
    os_ = np.array([r["A-own r3"]["still"] for r in R]) * 100; ws = np.array([r["A-walks r3"]["still"] for r in R]) * 100
    ok = ow.mean() >= wa.mean() - 5 and ow.min() >= 70
    print(f"\nNO COLLAPSE: A-own {ow.mean():.1f} vs A-walks {wa.mean():.1f} (need >= {wa.mean() - 5:.1f}), lowest A-own seed "
          f"{ow.min():.1f} (need >= 70) -> {'YES' if ok else 'NO'}")
    d, won = os_.mean() - ws.mean(), int((os_ > ws).sum())
    print(f"HELP STILL: A-own - A-walks still = {d:+.1f} (need >= +5), higher in {won}/5 (need >= 4) -> "
          f"{'YES' if d >= 5 and won >= 4 else 'NO'}")
    e, _ = extra("A-own r3")
    print(f"VALUES HONEST: A-own extra gap at 0.3 = {e:+.2f} (need |.| < 0.5) -> {'YES' if abs(e) < 0.5 else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
