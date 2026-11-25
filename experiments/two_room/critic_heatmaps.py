"""Look (no rule): heat maps of the planning cost, Two-Room, seed 0, E38's saved critics.

Rows: truth (or its proxy), latent distance (no training), TD critic (E38 R), QRL (E38 Q5k).
Columns:
  A, B    position maps: a STILL dot at every grid position vs a still goal (marked x).
          Truth proxy = shortest path length around the wall (still to still).
  C       velocity map: a dot AT goal A, arriving by coasting with velocity (vx, vy) on a grid,
          |v| <= 0.15 per axis (faster would need a speed above the top speed 0.5 one push
          earlier: v0 = v / 0.8^5). Truth = fewest pushes to "within 0.05 and speed < 0.05"
          (brute force, 11x11 pushes, up to 3; 4 = more).
Colour = RANK within each map (0 = lowest cost, 1 = highest): the planner only uses order and
relative margins, so the rank is what to compare between rows.
Run: PYTHONPATH=. python experiments/two_room/critic_heatmaps.py   -> out/critic_heatmaps.png"""
import numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.planning.critics import critic_net, Quasimetric
from experiments.two_room.two_room_r0 import TR, path_length
from experiments.two_room.rest_bias import truth_pushes

torch.set_num_threads(8)
SEED, N, NV, VMAX = 0, 41, 15, 0.15
GOALS = [(0.25, 0.5), (0.75, 0.3)]


def world_model(seed):
    torch.manual_seed(seed)                                    # = E30 N100 / E38
    world = TR(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    return world, agent


def still_z(agent, w, pos):
    s = np.hstack([pos, np.zeros_like(pos)]).astype(np.float32)
    f = torch.from_numpy(w.render(s))
    with torch.no_grad():
        return agent.encoder(torch.stack([f, f], 1), torch.zeros(len(s), 2))


def coasting_z(agent, w, goal, vel):
    """A dot reaching `goal` with velocity vel after one push of coasting (zero push):
    v0 = v / 0.8^5, and it moved sum_k 0.1 * v0 * 0.8^k on the way."""
    v0 = vel / 0.8 ** 5
    disp = 0.1 * v0 * sum(0.8 ** k for k in range(1, 6))
    s0 = np.hstack([goal - disp, v0]).astype(np.float32)
    s1 = np.hstack([np.repeat(goal[None], len(vel), 0), vel]).astype(np.float32)
    with torch.no_grad():
        return agent.encoder(torch.from_numpy(np.stack([w.render(s0), w.render(s1)], 1)),
                             torch.zeros(len(vel), 2)), s1


def rank01(v):
    """Rank within the map, ties averaged (the truth is whole pushes), scaled to 0..1."""
    from experiments.two_room.critic_capacity import avg_rank
    out = np.full(v.shape, np.nan); m = ~np.isnan(v)
    out[m] = avg_rank(v[m]) / max(m.sum() - 1, 1)
    return out


if __name__ == "__main__":
    world, agent = world_model(SEED)
    R = critic_net(); R.load_state_dict(torch.load(f"out/cache/e38/seed{SEED}_R.pt"))
    Q = Quasimetric(16); Q.load_state_dict(torch.load(f"out/cache/e38/seed{SEED}_Q5k.pt"))
    costs = {"latent distance": lambda z, g: ((z - g) ** 2).sum(1),
             "TD critic (E38 R)": lambda z, g: R(torch.cat([z, g], 1)).squeeze(1),
             "QRL (E38 Q5k)": lambda z, g: Q(z, g)}
    w = TR(seed=0)
    xs = np.linspace(0.01, 0.99, N)
    gx, gy = np.meshgrid(xs, xs)
    pos = np.stack([gx.ravel(), gy.ravel()], 1)
    solid = w.in_solid(pos)
    vs = np.linspace(-VMAX, VMAX, NV)
    vx, vy = np.meshgrid(vs, vs)
    vel = np.stack([vx.ravel(), vy.ravel()], 1)
    maps = {k: [] for k in ["truth"] + list(costs)}
    for g in GOALS:                                           # columns A, B
        gpos = np.array(g)
        zg = still_z(agent, w, gpos[None])
        zp = still_z(agent, w, pos)
        t = np.array([np.nan if solid[i] else path_length(pos[i], gpos) for i in range(len(pos))])
        maps["truth"].append(t)
        for k, c in costs.items():
            with torch.no_grad():
                v = c(zp, zg.expand(len(zp), -1)).numpy().astype(float)
            v[solid] = np.nan; maps[k].append(v)
    gpos = np.array(GOALS[0])                                 # column C
    zc, s1 = coasting_z(agent, w, gpos, vel.astype(np.float32))
    zg = still_z(agent, w, gpos[None])
    maps["truth"].append(truth_pushes(s1, world_cls=TR, grid_n=11).astype(float))
    for k, c in costs.items():
        with torch.no_grad():
            maps[k].append(c(zc, zg.expand(len(zc), -1)).numpy().astype(float))
    fig, ax = plt.subplots(4, 3, figsize=(11, 14))
    titles = [f"still dot vs goal A {GOALS[0]}", f"still dot vs goal B {GOALS[1]}", "at goal A, arriving with (vx, vy)"]
    for r, (k, ms) in enumerate(maps.items()):
        for c, m in enumerate(ms):
            a = ax[r, c]
            if c < 2:
                a.imshow(rank01(m).reshape(N, N), origin="lower", extent=[0, 1, 0, 1], cmap="viridis", vmin=0, vmax=1)
                a.plot(*GOALS[c], "rx", ms=10, mew=2)
                a.axvline(0.5, color="w", lw=0.5, ls=":")
            else:
                a.imshow(rank01(m).reshape(NV, NV), origin="lower", extent=[-VMAX, VMAX, -VMAX, VMAX], cmap="viridis", vmin=0, vmax=1)
                a.plot(0, 0, "rx", ms=10, mew=2); a.set_xlabel("vx"); a.set_ylabel("vy")
            if r == 0:
                a.set_title(titles[c], fontsize=9)
            if c == 0:
                a.set_ylabel(("truth (proxy: path length)\n" if k == "truth" else k + "\n") + "y", fontsize=9)
    fig.suptitle("Planning cost, rank within each map (dark = low cost = 'close'), Two-Room seed 0\n"
                 "row 1 col C truth = fewest pushes to 'there and still' (brute force)", fontsize=10)
    fig.tight_layout(); fig.savefig("out/critic_heatmaps.png", dpi=110)
    for k, ms in maps.items():                                 # rank agreement with truth, per map
        if k != "truth":
            def sp(a, b):
                from experiments.two_room.critic_capacity import spearman
                m = ~np.isnan(a) & ~np.isnan(b)
                return spearman(a[m], b[m])
            print(f"{k:20s} rank agreement with truth: A {sp(ms[0], maps['truth'][0]):.2f}  B {sp(ms[1], maps['truth'][1]):.2f}  "
                  f"velocity {sp(ms[2], maps['truth'][2]):.2f}")
    print("saved out/critic_heatmaps.png")
