"""E39: is the critic's near-goal structure under-trained, or systematic? TD and QRL snapshots
over training, Two-Room round 0, walks only, seeds 0 and 1.

Same world model and walks as E30 N100 / E38 (deterministic). Two critics, each trained LONGER
than usual (40k steps; TD normally 20k, QRL 20k in E36), with snapshots at
1200, 2000, 5200, 10000, 20000, 40000 steps. Per snapshot:
  NEAR rank   (E38: dots at a goal moving at 0-0.3, truth in whole pushes, ties averaged)
  FAR rank    (E38: still pairs vs path length around the wall)
  maps        goal-A position map and velocity map (as experiments/two_room/critic_heatmaps.py)
Behaviour (200 tasks: reached, still) at 2000, 10000, 20000, 40000.
Rules (docs/experiments/, E39, set before running), per critic, mean over the 2 seeds:
  STILL LEARNING   NEAR rank at 40k >= NEAR rank at 20k + 0.10
  DEGRADES         NEAR rank at 40k <= its best snapshot - 0.10, OR reached at 40k <= reached at 20k - 5
  PLATEAU          neither (more training neither helps nor hurts: the near structure is systematic)
Run one seed:  PYTHONPATH=. python experiments/two_room/critic_training_length.py SEED   (out/e39_seedSEED.json)
Summary + figure: PYTHONPATH=. python experiments/two_room/critic_training_length.py summary"""
import sys, copy, json, time, numpy as np, torch
torch.set_num_threads(1)
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.planning.critics import train_td, train_qrl, critic_net, Quasimetric
from experiments.two_room.two_room_r0 import TR, episodes, summarize, tr_start, tr_goal, path_length
from experiments.two_room.rest_bias import value_states, BINS
from experiments.two_room.any_goals import critic_values
from experiments.two_room.qrl_critic import AsCritic
from experiments.two_room.critic_capacity import far_pairs, far_values, spearman, affine_r2
from experiments.two_room.critic_heatmaps import still_z, coasting_z, N, NV, VMAX
torch.set_num_threads(1)                                   # critic_heatmaps sets 8 on import

SNAPS = [1200, 2000, 5200, 10000, 20000, 40000]
EVAL_AT = [2000, 10000, 20000, 40000]
SEEDS = [0, 1]
GOAL_A = np.array([0.25, 0.5])


def grid():
    w = TR(seed=0)
    xs = np.linspace(0.01, 0.99, N); gx, gy = np.meshgrid(xs, xs)
    pos = np.stack([gx.ravel(), gy.ravel()], 1)
    vs = np.linspace(-VMAX, VMAX, NV); vx, vy = np.meshgrid(vs, vs)
    return w, pos, w.in_solid(pos), np.stack([vx.ravel(), vy.ravel()], 1).astype(np.float32)


def one_seed(seed):
    torch.manual_seed(seed)
    world = TR(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    walks = walks_with_rests(world, 3000)
    vs = value_states(world_cls=TR)
    T = json.load(open("out/e34_truth.json")); nt = np.concatenate([T[f"{c}"] for c in BINS])
    order = np.concatenate([np.where(vs[3] == i)[0] for i in range(len(BINS))])
    fa, fb, L = far_pairs()
    w, pos, solid, vel = grid()
    zg = still_z(agent, w, GOAL_A[None]); zp = still_z(agent, w, pos); zc, _ = coasting_z(agent, w, GOAL_A, vel)
    res = {}
    for name in ["TD", "QRL"]:
        kept = {}
        if name == "TD":
            train_td(world, agent.encoder, agent.predictor, walks, seed, verbose=False, steps=40000,
                     on_copy=lambda st, c: kept.__setitem__(st, copy.deepcopy(c)) if st in SNAPS else None)
            wrap = lambda m: m
        else:
            train_qrl(world, agent.encoder, agent.predictor, walks, seed, verbose=False, steps=40000, snap_at=SNAPS,
                      snap=lambda st, d: kept.__setitem__(st, copy.deepcopy(d)))
            wrap = AsCritic
        out = {}
        for st in SNAPS:
            c = wrap(kept[st]); c.eval()
            V = critic_values(agent, c, *vs[:3])[order]; F = far_values(agent, c, fa, fb)
            with torch.no_grad():
                pm = c(torch.cat([zp, zg.expand(len(zp), -1)], 1)).squeeze(1).numpy().astype(float)
                vm = c(torch.cat([zc, zg.expand(len(zc), -1)], 1)).squeeze(1).numpy().astype(float)
            pm[solid] = np.nan
            o = dict(near=spearman(V, nt), near_r2=affine_r2(V, nt), far=spearman(F, L),
                     pos_map=pm.tolist(), vel_map=vm.tolist())
            if st in EVAL_AT:
                r = summarize(episodes(agent, c, tr_start, tr_goal, TR))
                o.update(reached=r["reached"], still=r["still"])
            out[str(st)] = o
            print(f"seed {seed} {name} {st:6d}: near {o['near']:.2f} (R2 {o['near_r2']:.2f}) far {o['far']:.2f}"
                  + (f" | reached {o['reached']:.1%} still {o['still']:.1%}" if "reached" in o else ""), flush=True)
        res[name] = out
    json.dump(res, open(f"out/e39_seed{seed}.json", "w"))


def summary():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from experiments.two_room.critic_heatmaps import rank01
    R = [json.load(open(f"out/e39_seed{s}.json")) for s in SEEDS]
    print("E39 SUMMARY (mean over seeds " + ", ".join(map(str, SEEDS)) + ")")
    print(f"{'critic':6s}{'steps':>7s}{'near':>7s}{'near R2':>9s}{'far':>7s}{'reached':>9s}{'still':>7s}")
    for k in ["TD", "QRL"]:
        for st in SNAPS:
            g = lambda f: np.mean([r[k][str(st)][f] for r in R])
            line = f"{k:6s}{st:7d}{g('near'):7.2f}{g('near_r2'):9.2f}{g('far'):7.2f}"
            if "reached" in R[0][k][str(st)]:
                line += f"{g('reached') * 100:9.1f}{g('still') * 100:7.1f}"
            print(line)
    print()
    for k in ["TD", "QRL"]:
        n = {st: np.mean([r[k][str(st)]["near"] for r in R]) for st in SNAPS}
        rc = {st: np.mean([r[k][str(st)]["reached"] for r in R]) * 100 for st in EVAL_AT}
        learning = n[40000] >= n[20000] + 0.10
        degrades = n[40000] <= max(n.values()) - 0.10 or rc[40000] <= rc[20000] - 5
        print(f"{k}: near 20k {n[20000]:.2f} -> 40k {n[40000]:.2f} (best {max(n.values()):.2f}); reached 20k {rc[20000]:.1f} -> 40k {rc[40000]:.1f}"
              f" -> {'STILL LEARNING' if learning else 'DEGRADES' if degrades else 'PLATEAU'}")
    fig, ax = plt.subplots(4, len(SNAPS), figsize=(2.3 * len(SNAPS), 9.5))
    for row, (k, m, n_) in enumerate([("TD", "pos_map", N), ("TD", "vel_map", NV), ("QRL", "pos_map", N), ("QRL", "vel_map", NV)]):
        for c, st in enumerate(SNAPS):
            a = ax[row, c]
            v = np.array(R[0][k][str(st)][m])
            ext = [0, 1, 0, 1] if m == "pos_map" else [-VMAX, VMAX, -VMAX, VMAX]
            a.imshow(rank01(v).reshape(n_, n_), origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=1)
            a.plot(*(GOAL_A if m == "pos_map" else (0, 0)), "rx", ms=7, mew=2)
            a.set_xticks([]); a.set_yticks([])
            if row == 0:
                a.set_title(f"{st} steps", fontsize=9)
            if c == 0:
                a.set_ylabel(f"{k}\n{'position' if m == 'pos_map' else 'velocity at goal'}", fontsize=9)
    fig.suptitle("E39: cost maps over training (seed 0, rank colour, dark = close)", fontsize=10)
    fig.tight_layout(); fig.savefig("out/e39_training_strips.png", dpi=110)
    print("saved out/e39_training_strips.png")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
