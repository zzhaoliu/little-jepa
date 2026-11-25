"""E34: critic recipe A (goals = ANY future moment, encoded as seen) vs the rest recipe, Two-Room
round 0, walks only, 5 seeds. Sanity check before the own-episode test (E35).

Per seed: the E30 N100 world model (retrained exactly, deterministic), the same 3000 walks with
rests. Two critics, same TD rule, steps and seed; ONE change: which moments are goals.
  R: goal moments only right after 3 zero pushes, goal encoded "still" (frame twice, zero push).
  A: every moment is a goal, encoded as it was seen (2 frames + push: moving goals included).
Eval: the 200 Two-Room tasks (E30 episode loop). Values: dots at a goal in a room's interior
moving at speed s (E33 b, Two-Room physics); gap = critic - true fewest pushes.
Rules (docs/experiments/, E34, set before running), mean over 5 seeds:
  NO HARM          A reached >= R reached - 2 points
  VALUE BIAS GONE  A: gap(0.3) - gap(0) < 0.5 push
Run one seed:  PYTHONPATH=. python experiments/two_room/any_goals.py SEED | truth   (out/e34_*.json)
Summary:       PYTHONPATH=. python experiments/two_room/any_goals.py summary"""
import sys, json, numpy as np, torch
torch.set_num_threads(1)
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.planning.critics import train_td
from experiments.two_room.two_room_r0 import TR, episodes, summarize, tr_start, tr_goal
from experiments.two_room.rest_bias import value_states, truth_pushes, BINS


def critic_values(agent, critic, s0, p, s1):
    w = TR(seed=0)
    goal = np.hstack([s1[:, :2], np.zeros_like(s1[:, :2])]).astype(np.float32)
    with torch.no_grad():
        z = agent.encoder(torch.from_numpy(np.stack([w.render(s0), w.render(s1)], 1)), torch.from_numpy(p))
        gf = torch.from_numpy(w.render(goal))
        zg = agent.encoder(torch.stack([gf, gf], 1), torch.zeros(len(goal), 2))
        return critic(torch.cat([z, zg], 1)).squeeze(1).numpy()


def one_seed(seed):
    torch.manual_seed(seed)                                    # = E30 N100 / E32 round 0
    world = TR(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    walks = walks_with_rests(world, 3000)
    s0, p, s1, b = value_states(world_cls=TR)
    res = {}
    for name, goals in [("R", "rest"), ("A", "any")]:
        critic = train_td(world, agent.encoder, agent.predictor, walks, seed, verbose=False, goals=goals)
        r = summarize(episodes(agent, critic, tr_start, tr_goal, TR)); r.pop("_per_task")
        V = critic_values(agent, critic, s0, p, s1)
        r["V"] = {f"{c}": V[b == i].tolist() for i, c in enumerate(BINS)}
        res[name] = r
        print(f"seed {seed} {name}: reached {r['reached']:.1%} still {r['still']:.1%} | same {r['same room']:.1%} "
              f"door {r['door straight']:.1%} detour {r['detour']:.1%} | inner pins {r['inner_pin']:.1%} | "
              f"V by speed " + " / ".join(f"{np.mean(r['V'][f'{c}']):.2f}" for c in BINS), flush=True)
    json.dump(res, open(f"out/e34_seed{seed}.json", "w"))


def truth():
    s0, p, s1, b = value_states(world_cls=TR)
    T = truth_pushes(s1, world_cls=TR)
    json.dump({f"{c}": T[b == i].tolist() for i, c in enumerate(BINS)}, open("out/e34_truth.json", "w"))
    print("truth per speed:", {c: float(T[b == i].mean()) for i, c in enumerate(BINS)})


def summary():
    T = json.load(open("out/e34_truth.json")); R = [json.load(open(f"out/e34_seed{s}.json")) for s in range(5)]
    cols = ["reached", "still", "same room", "door straight", "detour", "inner_pin", "outer_pin"]
    print("E34 SUMMARY (mean over 5 seeds, %)")
    print(f"{'':10s}" + "".join(f"{c[:13]:>14s}" for c in cols))
    for k in "RA":
        print(f"{k:10s}" + "".join(f"{np.mean([r[k][c] for r in R]) * 100:14.1f}" for c in cols))
    for k in "RA":
        print(f"  {k} per seed reached: " + " / ".join(f"{r[k]['reached'] * 100:.1f}" for r in R))
    print("\nvalues: dots at a goal moving at speed s; gap = critic - truth (mean over seeds)")
    print(f"  {'speed':>6s}{'truth':>8s}{'R':>8s}{'R gap':>8s}{'A':>8s}{'A gap':>8s}")
    gap = {k: {} for k in "RA"}
    for c in BINS:
        t = np.array(T[f"{c}"])
        line = f"  {c:6.1f}{t.mean():8.2f}"
        for k in "RA":
            per = [np.mean(np.array(r[k]["V"][f"{c}"]) - t) for r in R]
            gap[k][c] = np.mean(per)
            line += f"{np.mean([np.mean(r[k]['V'][f'{c}']) for r in R]):8.2f}{gap[k][c]:8.2f}"
        print(line)
    for k in "RA":
        print(f"  {k}: gap(0.3) - gap(0) = {gap[k][0.3] - gap[k][0.0]:+.2f}")
    a = np.array([[r[k]["reached"] for r in R] for k in "RA"]) * 100
    d = a[1].mean() - a[0].mean()
    print(f"\nNO HARM: A - R = {d:+.1f} points (need >= -2) -> {'YES' if d >= -2 else 'NO'}")
    e = gap["A"][0.3] - gap["A"][0.0]
    print(f"VALUE BIAS GONE: A gap(0.3) - gap(0) = {e:+.2f} (need < 0.5) -> {'YES' if e < 0.5 else 'NO'}")


if __name__ == "__main__":
    a = sys.argv[1]
    summary() if a == "summary" else truth() if a == "truth" else one_seed(int(a))
