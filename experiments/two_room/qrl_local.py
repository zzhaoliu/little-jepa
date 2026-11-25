"""E37: QRL with LOCAL spread pairs. Two-Room round 0, walks only, 5 seeds.

ONE change from E36's Q: half of the spread pairs are local (same walk, 1..10 moments apart,
random order) instead of random over all 90,000 moments. Everything else as E36 (world model,
walks, links, saturation, multiplier, steps). E36's R and Q are deterministic per seed and are
reused from out/e36_seed*.json, not rerun.
Rules (docs/experiments/, E37, set before running), mean over 5 seeds:
  LOCALITY FIXED   |QL extra gap at 0.3| < 0.5 push
  NO HARM          QL reached >= R reached - 2   (R = 77.0)
  STILL NOT WORSE  QL still >= R still - 2       (R = 72.3)
Looks: values at 5k / 10k / 20k steps (are 20k needed?); training time; goal-format check;
rest pairs (two consecutive near-still moments of a rest: should stay small).
Run one seed:  PYTHONPATH=. python experiments/two_room/qrl_local.py SEED   (out/e37_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/two_room/qrl_local.py summary"""
import sys, json, time, numpy as np, torch
torch.set_num_threads(1)
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.planning.critics import train_qrl, encode_goals
from experiments.two_room.two_room_r0 import TR, episodes, summarize, tr_start, tr_goal
from experiments.two_room.rest_bias import value_states, BINS
from experiments.two_room.any_goals import critic_values
from experiments.two_room.qrl_critic import AsCritic, format_check


def rest_pairs(world, enc, d, walks):
    """d between consecutive moments t -> t+1 where push t was zero and both are near-still
    (speed <= 0.025): nearly the same state, one push of waiting apart."""
    st, ac = walks
    z = encode_goals(world, enc, st, ac, goals="any")[0]               # (W, T, D), moment t at index t-1
    sp = np.linalg.norm(st[:, 1:, 2:], axis=2)                         # speed at moments 1..T
    ok = (ac[:, 1:] == 0).all(2) & (sp[:, :-1] <= 0.025) & (sp[:, 1:] <= 0.025)
    w, t = np.nonzero(ok)
    with torch.no_grad():
        return float(d(z[w, t], z[w, t + 1]).mean()), int(len(w))


def one_seed(seed):
    torch.manual_seed(seed)                                             # = E30 N100 / E34 / E36
    world = TR(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    walks = walks_with_rests(world, 3000)
    vs = value_states(world_cls=TR)
    snaps = {}

    def snap(step, d):
        V = critic_values(agent, AsCritic(d), *vs[:3])
        snaps[step] = {f"{c}": V[vs[3] == i].tolist() for i, c in enumerate(BINS)}
    t = time.time()
    d = train_qrl(world, agent.encoder, agent.predictor, walks, seed, verbose=False, local_frac=0.5, snap=snap)
    train_s = time.time() - t
    critic = AsCritic(d)
    r = summarize(episodes(agent, critic, tr_start, tr_goal, TR)); r.pop("_per_task")
    V = critic_values(agent, critic, *vs[:3])
    snaps[20000] = {f"{c}": V[vs[3] == i].tolist() for i, c in enumerate(BINS)}
    r["V"] = snaps[20000]; r["snaps"] = snaps; r["train_s"] = train_s
    r["format"] = format_check(world, agent.encoder, d, walks)
    r["rest_pairs"] = rest_pairs(world, agent.encoder, d, walks)
    print(f"seed {seed} QL: reached {r['reached']:.1%} still {r['still']:.1%} | same {r['same room']:.1%} "
          f"door {r['door straight']:.1%} detour {r['detour']:.1%} | V by speed "
          + " / ".join(f"{np.mean(r['V'][f'{c}']):.2f}" for c in BINS)
          + f" | train {train_s:.0f}s | format {r['format'][0]:.2f}/{r['format'][1]:.2f} | rest pairs {r['rest_pairs'][0]:.2f}",
          flush=True)
    json.dump(r, open(f"out/e37_seed{seed}.json", "w"))


def summary():
    T = json.load(open("out/e34_truth.json"))
    E36 = [json.load(open(f"out/e36_seed{s}.json")) for s in range(5)]
    QL = [json.load(open(f"out/e37_seed{s}.json")) for s in range(5)]
    rows = {"R (TD, E36)": [e["R"] for e in E36], "Q (QRL random pairs, E36)": [e["Q"] for e in E36], "QL (QRL + local pairs)": QL}
    cols = ["reached", "still", "same room", "door straight", "detour", "inner_pin", "outer_pin"]
    print("E37 SUMMARY (mean over 5 seeds, %)")
    print(f"{'':28s}" + "".join(f"{c[:13]:>14s}" for c in cols) + f"{'train s':>9s}")
    for k, R in rows.items():
        print(f"{k:28s}" + "".join(f"{np.mean([r[c] for r in R]) * 100:14.1f}" for c in cols)
              + f"{np.mean([r['train_s'] for r in R]):9.0f}")
    print("  QL per seed reached | still: " + " / ".join(f"{r['reached'] * 100:.1f}" for r in QL) + "  |  "
          + " / ".join(f"{r['still'] * 100:.1f}" for r in QL))
    print("\nvalues: dots at a goal moving at speed s (mean over seeds)")
    print(f"  {'speed':>6s}{'truth':>8s}" + "".join(f"{k.split(' ')[0]:>8s}" for k in rows))
    ex = {}
    for k, R in rows.items():
        g = {c: np.mean([np.mean(np.array(r["V"][f"{c}"]) - np.array(T[f"{c}"])) for r in R]) for c in BINS}
        ex[k] = g[0.3] - g[0.0]
    for c in BINS:
        print(f"  {c:6.1f}{np.mean(T[f'{c}']):8.2f}" + "".join(f"{np.mean([np.mean(r['V'][f'{c}']) for r in R]):8.2f}" for R in rows.values()))
    print("  extra gap at 0.3: " + ", ".join(f"{k.split(' ')[0]} {v:+.2f}" for k, v in ex.items()))
    print("\nQL values over training (mean over seeds), speed 0 / 0.1 / 0.2 / 0.3:")
    for st in ["5000", "10000", "20000"]:
        print(f"  {st:>6s} steps: " + " / ".join(f"{np.mean([np.mean(r['snaps'][st][f'{c}']) for r in QL]):.2f}" for c in BINS))
    f = np.array([r["format"] for r in QL]); rp = np.array([r["rest_pairs"][0] for r in QL])
    print(f"\ngoal-format check: {f[:, 0].mean():.2f} / {f[:, 1].mean():.2f};  rest pairs d: {rp.mean():.2f} "
          f"(per seed {' / '.join(f'{v:.2f}' for v in rp)})")
    a = np.mean([r["reached"] for r in QL]) * 100; s_ = np.mean([r["still"] for r in QL]) * 100
    print(f"\nLOCALITY FIXED: QL extra gap at 0.3 = {ex['QL (QRL + local pairs)']:+.2f} (need |.| < 0.5) -> "
          f"{'YES' if abs(ex['QL (QRL + local pairs)']) < 0.5 else 'NO'}")
    print(f"NO HARM: QL reached {a:.1f} vs R 77.0 (need >= 75.0) -> {'YES' if a >= 75.0 else 'NO'}")
    print(f"STILL NOT WORSE: QL still {s_:.1f} vs R 72.3 (need >= 70.3) -> {'YES' if s_ >= 70.3 else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
