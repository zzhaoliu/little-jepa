"""E18 (a look): does the critic SEE the gap between the wall and a wall goal? 32x32, 5 seeds.
For each wall goal (70 tasks): walk a still dot along the line from its nearest wall out
through the goal. u = signed distance from the goal along that line (negative = toward the
wall; the wall itself is at u = -g, g = goal's distance from the wall). At each spot read:
  critic(z_spot, z_goal) in pushes, and the latent distance |z_spot - z_goal| (the map).
Reference: centre goals, same walk toward their nearest wall (no wall within reach).
Mirror test (the key one): for each wall goal, compare three spots at the SAME true distance
g from the goal: ON the wall (resting, and pressing into it) vs the mirror spot g further OUT.
If the map squeezes the wall strip, the wall spot looks closer than its mirror.
Run: PYTHONPATH=. python experiments/point_mass/critic_profile.py"""
import numpy as np, torch
from jepa.evaluation.reaching import make_tasks, NEAR_WALL
from experiments.point_mass.critic_hindsight import build

start, goal = make_tasks(200)
xy = goal[:, :2]
wall_d = np.minimum(xy, 1 - xy)                                   # (n, 2) distance to the near wall per axis
ax = wall_d.argmin(1)                                             # axis of the nearest wall
g = wall_d.min(1)                                                 # goal's distance from it
out = np.where(xy[np.arange(len(xy)), ax] < 0.5, 1.0, -1.0)      # direction pointing OUT of that wall
is_wall = g < NEAR_WALL
U = np.round(np.arange(-0.15, 0.1001, 0.01), 2)


def encode(enc, world, pos, push):
    s = np.hstack([pos, np.zeros_like(pos)]).astype(np.float32)
    f = torch.from_numpy(world.render(s))
    return enc(torch.stack([f, f], 1), torch.from_numpy(push.astype(np.float32)))


def spot(u):
    """(n, 2) positions at signed offset u (array (n,)) from each goal, along its wall normal."""
    p = xy.copy(); p[np.arange(len(p)), ax] += out * u
    return p


prof = {k: {u: [] for u in U} for k in ["wall C", "wall L", "centre C", "centre L"]}
mirror = {k: [] for k in ["at goal", "ON wall, resting", "ON wall, pressing", "mirror (same distance, out)"]}
zero = np.zeros((len(xy), 2))
for seed in [0, 1, 2, 3, 4]:
    world, agent, critic = build(seed, verbose=False)
    enc = agent.encoder
    C = lambda z, zg: critic(torch.cat([z, zg], 1)).squeeze(1).numpy()
    with torch.no_grad():
        zg = encode(enc, world, xy, zero)
        for u in U:
            valid = u >= -g - 1e-9                                 # spot inside the box
            z = encode(enc, world, np.clip(spot(np.full(len(xy), u)), 0, 1), zero)
            c, l = C(z, zg), (z - zg).norm(dim=1).numpy()
            for name, m in [("wall", is_wall & valid), ("centre", ~is_wall & valid)]:
                if m.any():
                    prof[f"{name} C"][u].append(c[m].mean()); prof[f"{name} L"][u].append(l[m].mean())
        press = np.zeros((len(xy), 2)); press[np.arange(len(xy)), ax] = -out    # full push INTO the wall
        on_wall = spot(-g)
        for k, (pos, push) in {"at goal": (xy, zero), "ON wall, resting": (on_wall, zero),
                               "ON wall, pressing": (on_wall, press),
                               "mirror (same distance, out)": (spot(g), zero)}.items():
            mirror[k].append(C(encode(enc, world, pos, push), zg)[is_wall])
    print(f"  seed {seed} done")

print("\nprofile: mean over tasks, then mean ± std over 5 seeds. u < 0 = toward the wall.")
print(f"  {'u':>6s} | {'wall goals: critic':>18s} {'latent':>8s} | {'centre goals: critic':>20s} {'latent':>8s}")
for u in U:
    cells = []
    for k in ["wall C", "wall L", "centre C", "centre L"]:
        v = prof[k][u]
        cells.append(f"{np.mean(v):6.2f}" if len(v) == 5 else "     -")
    print(f"  {u:+6.2f} | {cells[0]:>18s} {cells[1]:>8s} | {cells[2]:>20s} {cells[3]:>8s}")

print(f"\nmirror test, wall goals (n = {is_wall.sum()} per seed): critic in pushes, mean ± std over seeds")
for k, v in mirror.items():
    m = np.array([x.mean() for x in v])
    print(f"  {k:28s} {m.mean():5.2f} ± {m.std():.2f}")
wall_vs_mirror = np.concatenate([w < m for w, m in zip(mirror["ON wall, resting"], mirror["mirror (same distance, out)"])])
press_vs_mirror = np.concatenate([w < m for w, m in zip(mirror["ON wall, pressing"], mirror["mirror (same distance, out)"])])
print(f"  wall spot rated BETTER than its mirror: resting {wall_vs_mirror.mean():.0%}, pressing {press_vs_mirror.mean():.0%}")
