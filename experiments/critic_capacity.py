"""E38: three single-cause checks on the critic, Two-Room round 0, walks only, 5 seeds.

Same world model (E30 N100) and walks for all. Critics:
  R      TD rest recipe, width 128, 20k steps (= E34/E36 R; must reproduce 77.0 / 72.3)
  TD256  the same, width 256            } capacity of the critic we trust
  TD64   the same, width 64             }
  Q5k    QRL as E36 (random spread pairs), 5k steps          baseline for the two below
  QK5k   QRL, half the spread pairs = the step's own links    (learner's idea)
  QW5k   QRL with phi 4x wider (hidden 512)                   (capacity)
Valid value tests (E37 critique: the planner only needs order and relative margins):
  NEAR  the 256 dots at a goal moving at 0-0.3 (E34 truth, tolerance definition): Spearman rank
        correlation, and R^2 after the best fit a * critic + b (scale and shift don't matter)
  FAR   400 pairs of still states anywhere: Spearman between critic and the shortest path
        length around the wall (still to still, so pushes grow with path length)
Rules (docs/EXPERIMENTS.md, E38, set before running), mean over 5 seeds:
  LINK SPREAD HELPS     QK5k - Q5k still >= +5 AND higher in >= 4 of 5 seeds
  QRL CAPACITY HELPS    QW5k - Q5k still >= +5 AND higher in >= 4 of 5 seeds
  TD CAPACITY MATTERS   TD256 or TD64 differs from R by >= 5 points reached (either way)
  PARK QRL              best QRL variant's still < R still - 2  -> park QRL
Weights saved to out/cache/e38/.
Run one seed:  PYTHONPATH=. python experiments/critic_capacity.py SEED   (out/e38_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/critic_capacity.py summary"""
import sys, os, json, time, numpy as np, torch
torch.set_num_threads(1)
from jepa.data import data_maker, batches, walks_with_rests
from jepa.brain import Encoder, Predictor, CEM
from jepa.agent import Agent
from jepa.cost import train_td, train_qrl
from experiments.two_room_r0 import TR, episodes, summarize, tr_start, tr_goal, path_length
from experiments.rest_bias import value_states, BINS
from experiments.any_goals import critic_values
from experiments.qrl_critic import AsCritic

VARIANTS = {"R": ("td", dict(hidden=128)), "TD256": ("td", dict(hidden=256)), "TD64": ("td", dict(hidden=64)),
            "Q5k": ("qrl", dict(steps=5000)), "QK5k": ("qrl", dict(steps=5000, link_frac=0.5)),
            "QW5k": ("qrl", dict(steps=5000, hidden=512))}


def far_pairs(n=400, seed=4242):
    w = TR(seed=seed)
    a, b = w.sample_states(n), w.sample_states(n)
    a[:, 2:] = 0; b[:, 2:] = 0
    L = np.array([path_length(x, y) for x, y in zip(a[:, :2], b[:, :2])])
    return a, b, L


def avg_rank(x):
    """Ranks with TIES AVERAGED (the truth is whole pushes, full of ties; breaking ties by order
    made E38's first near-rank numbers too low: TD 0.52 -> 0.67)."""
    x = np.asarray(x, float); r = np.empty(len(x)); r[np.argsort(x, kind="mergesort")] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v; r[m] = r[m].mean()
    return r


def spearman(x, y):
    return float(np.corrcoef(avg_rank(x), avg_rank(y))[0, 1])


def affine_r2(v, t):
    A = np.stack([v, np.ones_like(v)], 1)
    coef = np.linalg.lstsq(A, t, rcond=None)[0]
    res = t - A @ coef
    return float(1 - (res ** 2).sum() / ((t - t.mean()) ** 2).sum())


def far_values(agent, critic, a, b):
    w = TR(seed=0)
    with torch.no_grad():
        fa, fb = torch.from_numpy(w.render(a)), torch.from_numpy(w.render(b))
        za = agent.encoder(torch.stack([fa, fa], 1), torch.zeros(len(a), 2))
        zb = agent.encoder(torch.stack([fb, fb], 1), torch.zeros(len(b), 2))
        return critic(torch.cat([za, zb], 1)).squeeze(1).numpy()


def one_seed(seed):
    torch.manual_seed(seed)                                         # = E30 N100 / E34 / E36
    world = TR(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    walks = walks_with_rests(world, 3000)
    vs = value_states(world_cls=TR)
    T = json.load(open("out/e34_truth.json"))
    near_truth = np.concatenate([np.array(T[f"{c}"]) for c in BINS])
    order = np.concatenate([np.where(vs[3] == i)[0] for i in range(len(BINS))])
    fa, fb, L = far_pairs()
    os.makedirs("out/cache/e38", exist_ok=True)
    res = {}
    for name, (kind, kw) in VARIANTS.items():
        t = time.time()
        if kind == "td":
            critic = train_td(world, agent.encoder, agent.predictor, walks, seed, verbose=False, **kw)
            torch.save(critic.state_dict(), f"out/cache/e38/seed{seed}_{name}.pt")
        else:
            d = train_qrl(world, agent.encoder, agent.predictor, walks, seed, verbose=False, **kw)
            torch.save(d.state_dict(), f"out/cache/e38/seed{seed}_{name}.pt")
            critic = AsCritic(d)
        train_s = time.time() - t
        r = summarize(episodes(agent, critic, tr_start, tr_goal, TR)); r.pop("_per_task")
        Vraw = critic_values(agent, critic, *vs[:3])
        V = Vraw[order]                                         # bin order, matching near_truth
        F = far_values(agent, critic, fa, fb)
        r.update(train_s=train_s, near_spearman=spearman(V, near_truth), near_affine_r2=affine_r2(V, near_truth),
                 far_spearman=spearman(F, L), V={f"{c}": Vraw[vs[3] == i].tolist() for i, c in enumerate(BINS)})
        res[name] = r
        print(f"seed {seed} {name}: reached {r['reached']:.1%} still {r['still']:.1%} | near rank {r['near_spearman']:.2f} "
              f"affine R2 {r['near_affine_r2']:.2f} | far rank {r['far_spearman']:.2f} | train {train_s:.0f}s", flush=True)
    json.dump(res, open(f"out/e38_seed{seed}.json", "w"))


def summary():
    R = [json.load(open(f"out/e38_seed{s}.json")) for s in range(5)]
    T = json.load(open("out/e34_truth.json")); nt = np.concatenate([T[f"{c}"] for c in BINS])
    for r in R:                                        # recompute near rank with ties averaged
        for k in VARIANTS:
            r[k]["near_spearman"] = spearman(np.concatenate([r[k]["V"][f"{c}"] for c in BINS]), nt)
    cols = ["reached", "still", "same room", "door straight", "detour"]
    print("E38 SUMMARY (mean over 5 seeds; % for behaviour)")
    print(f"{'':7s}" + "".join(f"{c[:13]:>14s}" for c in cols)
          + f"{'near rank':>11s}{'near aff R2':>12s}{'far rank':>10s}{'train s':>9s}")
    for k in VARIANTS:
        print(f"{k:7s}" + "".join(f"{np.mean([r[k][c] for r in R]) * 100:14.1f}" for c in cols)
              + f"{np.mean([r[k]['near_spearman'] for r in R]):11.2f}{np.mean([r[k]['near_affine_r2'] for r in R]):12.2f}"
              + f"{np.mean([r[k]['far_spearman'] for r in R]):10.2f}{np.mean([r[k]['train_s'] for r in R]):9.0f}")
    print("\nper seed reached | still:")
    for k in VARIANTS:
        print(f"  {k:6s} " + " / ".join(f"{r[k]['reached'] * 100:.1f}" for r in R) + "  |  "
              + " / ".join(f"{r[k]['still'] * 100:.1f}" for r in R))
    g = lambda k, f: np.array([r[k][f] for r in R]) * 100
    print()
    for v, rule in [("QK5k", "LINK SPREAD HELPS"), ("QW5k", "QRL CAPACITY HELPS")]:
        dlt, won = g(v, "still").mean() - g("Q5k", "still").mean(), int((g(v, "still") > g("Q5k", "still")).sum())
        print(f"{rule}: {v} - Q5k still = {dlt:+.1f} (need >= +5), higher in {won}/5 (need >= 4) -> "
              f"{'YES' if dlt >= 5 and won >= 4 else 'NO'}")
    d256, d64 = g("TD256", "reached").mean() - g("R", "reached").mean(), g("TD64", "reached").mean() - g("R", "reached").mean()
    print(f"TD CAPACITY MATTERS: TD256 - R = {d256:+.1f}, TD64 - R = {d64:+.1f} (either |.| >= 5) -> "
          f"{'YES' if max(abs(d256), abs(d64)) >= 5 else 'NO'}")
    best = max(g(k, "still").mean() for k in ["Q5k", "QK5k", "QW5k"])
    print(f"PARK QRL: best QRL still {best:.1f} vs R still {g('R', 'still').mean():.1f} - 2 -> "
          f"{'PARK' if best < g('R', 'still').mean() - 2 else 'KEEP'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
