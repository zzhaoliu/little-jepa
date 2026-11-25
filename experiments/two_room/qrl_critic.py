"""E36: quasimetric critic (QRL, any-moment goals) vs the TD rest recipe, Two-Room round 0, walks
only, 5 seeds. Paired: same world model (E30 N100), same walks. ONE change: the critic.
  R: TD critic, rest recipe (= E34 R; must reproduce 77.0 reached, 72.3 still).
  Q: quasimetric critic trained by QRL (jepa/planning/costs.py + critics.py train_qrl; docs/explainers/QRL-CRITIC.md).
Rules (docs/experiments/, E36, set before running), mean over 5 seeds:
  NO HARM            Q reached >= R reached - 2
  STILL NOT WORSE    Q still >= R still - 2
  VALUES HONEST      |Q extra gap at 0.3| < 0.5 push (E34 value states and truth)
Looks: training time; goal-format check d(rest-end z, its still-format z) both ways.
Run one seed:  PYTHONPATH=. python experiments/two_room/qrl_critic.py SEED   (out/e36_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/two_room/qrl_critic.py summary"""
import sys, json, time, numpy as np, torch
torch.set_num_threads(1)
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.planning.critics import train_td, train_qrl, encode_goals
from experiments.two_room.two_room_r0 import TR, episodes, summarize, tr_start, tr_goal
from experiments.two_room.rest_bias import value_states, BINS
from experiments.two_room.any_goals import critic_values


class AsCritic(torch.nn.Module):
    """Wrap d(z, g) so it looks like the old critic: net(cat[z, g]) -> (M, 1)."""
    def __init__(self, d, D=16):
        super().__init__(); self.d, self.D = d, D

    def forward(self, x):
        return self.d(x[:, :self.D], x[:, self.D:]).unsqueeze(1)


def format_check(world, enc, d, walks):
    """Rest-end moments: d(z as seen, z in task-goal format) and back. Both should be ~0."""
    z, zg, gw, gt = encode_goals(world, enc, *walks)              # rest-end moments, both formats
    k = torch.randperm(len(gw), generator=torch.Generator().manual_seed(0))[:2000]
    a, b = z[gw[k], gt[k]], zg[gw[k], gt[k]]
    with torch.no_grad():
        return float(d(a, b).mean()), float(d(b, a).mean())


def one_seed(seed):
    torch.manual_seed(seed)                                         # = E30 N100 / E34
    world = TR(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    walks = walks_with_rests(world, 3000)
    vs = value_states(world_cls=TR)
    res = {}
    for name in ["R", "Q"]:
        t = time.time(); log = []
        if name == "R":
            critic = train_td(world, agent.encoder, agent.predictor, walks, seed, verbose=False)
        else:
            d = train_qrl(world, agent.encoder, agent.predictor, walks, seed, verbose=False, log=log)
            critic = AsCritic(d)
        train_time = time.time() - t
        r = summarize(episodes(agent, critic, tr_start, tr_goal, TR)); r.pop("_per_task")
        V = critic_values(agent, critic, *vs[:3])
        r["V"] = {f"{c}": V[vs[3] == i].tolist() for i, c in enumerate(BINS)}
        r["train_s"] = train_time
        if name == "Q":
            r["format"] = format_check(world, agent.encoder, d, walks); r["log"] = log
        res[name] = r
        print(f"seed {seed} {name}: reached {r['reached']:.1%} still {r['still']:.1%} | same {r['same room']:.1%} "
              f"door {r['door straight']:.1%} detour {r['detour']:.1%} | inner pins {r['inner_pin']:.1%} | "
              f"V by speed " + " / ".join(f"{np.mean(r['V'][f'{c}']):.2f}" for c in BINS)
              + f" | train {train_time:.0f}s" + (f" | format {r['format'][0]:.2f} / {r['format'][1]:.2f}" if name == "Q" else ""),
              flush=True)
    json.dump(res, open(f"out/e36_seed{seed}.json", "w"))


def summary():
    T = json.load(open("out/e34_truth.json")); R = [json.load(open(f"out/e36_seed{s}.json")) for s in range(5)]
    cols = ["reached", "still", "same room", "door straight", "detour", "inner_pin", "outer_pin"]
    print("E36 SUMMARY (mean over 5 seeds, %)")
    print(f"{'':6s}" + "".join(f"{c[:13]:>14s}" for c in cols) + f"{'train s':>9s}")
    for k in "RQ":
        print(f"{k:6s}" + "".join(f"{np.mean([r[k][c] for r in R]) * 100:14.1f}" for c in cols)
              + f"{np.mean([r[k]['train_s'] for r in R]):9.0f}")
    for k in "RQ":
        print(f"  {k} per seed reached | still: " + " / ".join(f"{r[k]['reached'] * 100:.1f}" for r in R) + "  |  "
              + " / ".join(f"{r[k]['still'] * 100:.1f}" for r in R))
    print("\nvalues: dots at a goal moving at speed s; gap = critic - truth")
    print(f"  {'speed':>6s}{'truth':>8s}{'R':>8s}{'R gap':>8s}{'Q':>8s}{'Q gap':>8s}")
    gap = {k: {} for k in "RQ"}
    for c in BINS:
        t = np.array(T[f"{c}"]); line = f"  {c:6.1f}{t.mean():8.2f}"
        for k in "RQ":
            gap[k][c] = np.mean([np.mean(np.array(r[k]["V"][f"{c}"]) - t) for r in R])
            line += f"{np.mean([np.mean(r[k]['V'][f'{c}']) for r in R]):8.2f}{gap[k][c]:8.2f}"
        print(line)
    for k in "RQ":
        print(f"  {k}: extra gap at 0.3 = {gap[k][0.3] - gap[k][0.0]:+.2f}")
    f = np.array([r["Q"]["format"] for r in R])
    print(f"\ngoal-format check (Q): d(rest-end z -> task-goal format) {f[:, 0].mean():.2f}, back {f[:, 1].mean():.2f}")
    a = {k: np.array([r[k]["reached"] for r in R]) * 100 for k in "RQ"}
    s = {k: np.array([r[k]["still"] for r in R]) * 100 for k in "RQ"}
    print(f"\nNO HARM: Q - R reached = {a['Q'].mean() - a['R'].mean():+.1f} (need >= -2) -> {'YES' if a['Q'].mean() >= a['R'].mean() - 2 else 'NO'}")
    print(f"STILL NOT WORSE: Q - R still = {s['Q'].mean() - s['R'].mean():+.1f} (need >= -2) -> {'YES' if s['Q'].mean() >= s['R'].mean() - 2 else 'NO'}")
    e = gap["Q"][0.3] - gap["Q"][0.0]
    print(f"VALUES HONEST: Q extra gap at 0.3 = {e:+.2f} (need |.| < 0.5) -> {'YES' if abs(e) < 0.5 else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
