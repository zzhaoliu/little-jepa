"""Look (no rule), after E43: the pins that true physics + 4x search do not fix. What does the
critic ask for? 8 of the 25 cases, the 48k agent (out/cache/e43), true physics imagining (as
E43 TRUE: CEM 300 samples, seed 0, the chosen tasks of a seed played together).
Per case: the path (true positions, 40 pushes) over the critic's cost map for that goal (a STILL
dot at every grid position vs the still goal; colour = rank, dark = cheap), plus numbers:
  - final distance to the goal, final speed;
  - pin rank by the critic vs by the truth proxy (shortest path length around the wall):
    the share of open grid positions the critic / the truth rates as closer than the pin.
    Critic << truth = the critic thinks the pin is closer than it is (a false valley).
Run: PYTHONPATH=. python experiments/two_room/pins_critic_look.py   -> out/pins_critic_look.png"""
import json, numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from jepa.planning.cem import CEM
from experiments.two_room.two_room_r0 import TR, tr_start, tr_goal, path_length
from experiments.point_mass.swap_imagination import TrueImagination
from experiments.two_room.swap_failures_48k import build
from experiments.two_room.critic_heatmaps import still_z
from experiments.two_room.swap_near_miss import classify
torch.set_num_threads(8)

CASES = [(0, 21), (0, 65), (0, 131), (1, 101), (2, 42), (3, 75), (4, 28), (4, 144)]
N = 41


def replay(agent, critic, idx):
    C = lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1)
    planner = CEM(cost=lambda zr, g: C(zr[:, 4:], g))
    imag = TrueImagination(TR(seed=0), agent.encoder)
    torch.manual_seed(0)
    env = TR(); frames = env.reset(len(idx), start=tr_start[idx])
    agent.reset(len(idx)); agent.receive_goal(env.render(tr_goal[idx]))
    path, vals = [env.true_state()], []
    with torch.no_grad():
        for _ in range(40):
            agent.observe(frames)
            vals.append(C(agent._z_now, agent._z_goal).numpy())
            zr = torch.cat([torch.from_numpy(env.true_state()), agent._z_now], 1)
            push = planner(zr, agent._z_goal, imag, agent.low, agent.high)
            agent.last_push = push
            frames = env.respond(push.numpy()); path.append(env.true_state())
    return np.stack(path, 1), np.stack(vals, 1)


if __name__ == "__main__":
    w = TR(seed=0)
    xs = np.linspace(0.01, 0.99, N); gx, gy = np.meshgrid(xs, xs)
    pos = np.stack([gx.ravel(), gy.ravel()], 1); solid = w.in_solid(pos)
    fig, ax = plt.subplots(2, 4, figsize=(18, 9.5)); ax = ax.ravel()
    k = 0
    for seed in sorted({s for s, _ in CASES}):
        agent, critic = build(seed)
        idx = np.array([t for s, t in CASES if s == seed])
        path, vals = replay(agent, critic, idx)
        out = classify(path[:, -1], tr_goal[idx])
        for n, t in enumerate(idx):
            g = tr_goal[t, :2]
            with torch.no_grad():
                zg = still_z(agent, w, g[None]); zp = still_z(agent, w, pos)
                cmap = critic(torch.cat([zp, zg.expand(len(zp), -1)], 1)).squeeze(1).numpy().astype(float)
            truth = np.array([np.nan if solid[i] else path_length(pos[i], g) for i in range(len(pos))])
            cmap[solid] = np.nan
            fin = path[n, -1]
            with torch.no_grad():
                cpin = critic(torch.cat([still_z(agent, w, fin[None, :2]), zg], 1)).item()
            tpin = path_length(np.clip(fin[:2], 0.01, 0.99), g)
            open_ = ~solid
            r_c = float((cmap[open_] < cpin).mean()); r_t = float((truth[open_] < tpin).mean())
            d = np.linalg.norm(fin[:2] - g); v = np.linalg.norm(fin[2:])
            from jepa.tools.diagnostics import avg_rank
            rk = np.full(len(pos), np.nan); rk[open_] = avg_rank(cmap[open_]) / (open_.sum() - 1)
            a = ax[k]; k += 1
            a.imshow(rk.reshape(N, N), origin="lower", extent=[0, 1, 0, 1], cmap="viridis", vmin=0, vmax=1)
            a.plot(path[n, :, 0], path[n, :, 1], "w.-", ms=3, lw=0.8)
            a.plot(*path[n, 0, :2], "wo", ms=7); a.plot(*g, "rx", ms=11, mew=2.5); a.plot(*fin[:2], "ms", ms=7)
            a.set_title(f"seed {seed} task {t}: {out[n]}\nend {d:.3f} from goal, speed {v:.3f}\n"
                        f"closer than the pin: critic {r_c:.0%}, truth {r_t:.0%}", fontsize=9)
            print(f"seed {seed} task {t:3d}: {out[n]:15s} end dist {d:.3f} speed {v:.3f} | pin closer-than share: "
                  f"critic {r_c:.0%} truth {r_t:.0%} | critic along path: start {vals[n, 0]:.1f} min {vals[n].min():.1f} "
                  f"end {vals[n, -1]:.1f} | critic at the goal itself {critic(torch.cat([zg, zg], 1)).item():.2f}", flush=True)
    fig.suptitle("E43 pins left with true physics: path (white, o = start, magenta = end) over the critic's cost "
                 "for a still dot (rank, dark = cheap), x = goal", fontsize=11)
    fig.tight_layout(); fig.savefig("out/pins_critic_look.png", dpi=95)
    print("saved out/pins_critic_look.png")
