"""Teaching trace for the TD critic (no experiment, no rule): seed 0, round-0 agent (cached).
Part 1: ONE training example, every number of the step rule shown.
Part 2: how values spread backward during training (snapshots at target refreshes).
Part 3: cost in numbers.
Run: PYTHONPATH=. python experiments/point_mass/td_example.py"""
import copy, time, numpy as np, torch
from experiments.point_mass.td_critic import round0, train_critic_td, K, STEPS, COPY_EVERY, BATCH

torch.manual_seed(0)
world, agent, critic, keep = round0(0)
enc, pred = agent.encoder, agent.predictor
V = lambda c, z, g: c(torch.cat([z, g], 1)).squeeze(1)


def z_still(xy, push=(0.0, 0.0)):
    """Encode 'dot at xy, not moving' (same frame twice) with previous push `push`."""
    s = np.zeros((len(xy), 4), np.float32); s[:, :2] = xy
    f = torch.from_numpy(world.render(s))
    return enc(torch.stack([f, f], 1), torch.tensor([push] * len(xy), dtype=torch.float32))


def true_next(xy, push):
    """Real physics: hold `push` for 5 ticks from a still dot at xy -> (x, y, speed)."""
    s = np.array([[*xy, 0, 0]], np.float32)
    for _ in range(world.ticks_per_act):
        s = world.step(s, np.array([push], np.float32))
    return s[0, 0], s[0, 1], np.linalg.norm(s[0, 2:])


print("PART 1: one example. Dot still at (0.30, 0.50); goal = still at (0.50, 0.50), 0.20 to the right.")
here, goal = np.array([[0.30, 0.50]]), np.array([[0.50, 0.50]])
with torch.no_grad():
    zh, zg = z_still(here), z_still(goal)
    pushes = [(0.0, 0.0), (1.0, 0.0), (0.5, 0.0), (0.7, 0.7), (0.0, 1.0), (-1.0, 0.0), (-0.3, -0.8), (0.2, 0.4)]
    names = ["stay (zero push)", "full right", "half right", "up-right", "up", "full left", "down-left", "small up-right"]
    print(f"  {'candidate':18s} {'push':>13s} | {'real next x, y':>15s} {'speed':>6s} | V_slow(imagined next) pushes to go")
    vals = []
    for nm, p in zip(names, pushes):
        zn = pred(zh, torch.tensor([p]))
        v = V(critic, zn, zg).item(); vals.append(v)
        x, y, sp = true_next(here[0], p)
        print(f"  {nm:18s} ({p[0]:+.1f}, {p[1]:+.1f}) | ({x:.3f}, {y:.3f}) {sp:6.3f} | {v:5.2f}")
    b = int(np.argmin(vals))
    print(f"  best candidate: {names[b]} ({vals[b]:.2f})  ->  target for V(here) = 1 + {vals[b]:.2f} = {1 + vals[b]:.2f}")
    print(f"  the critic's own V(here) after training: {V(critic, zh, zg).item():.2f}")
    print(f"  at the goal itself, V(goal, goal) = {V(critic, zg, zg).item():.2f} (the rule only says 0 at the exact end moment)")

print("\nPART 2: values spreading backward. Retrain the same critic, snapshot at refreshes.")
snaps = {}
want = {400, 1200, 2000, 4000, 8000, 20000}
t = time.time()
train_critic_td(world, enc, pred, keep["walks"], 0, verbose=False,
                on_copy=lambda s, c: snaps.__setitem__(s, copy.deepcopy(c)) if s in want else None)
dt = time.time() - t
ds = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
rng = np.random.default_rng(1)
g = rng.uniform(0.2, 0.8, (300, 2))                       # 300 goals in the open
ang = rng.uniform(0, 2 * np.pi, 300); u = np.stack([np.cos(ang), np.sin(ang)], 1)
print("  mean V(still dot at distance d, still goal), 300 random goals; columns = distance d")
print(f"  {'after step':>10s} | " + " ".join(f"{d:5.2f}" for d in ds))
with torch.no_grad():
    zg = z_still(g)
    for s in sorted(snaps):
        row = []
        for d in ds:
            row.append(V(snaps[s], z_still(np.clip(g + d * u, 0, 1)), zg).mean().item())
        print(f"  {s:10d} | " + " ".join(f"{v:5.2f}" for v in row))
# true pushes needed (oracle count) for a still dot at distance d, for comparison: greedy full push toward goal then brake is complex;
# show the walks' label scale instead
print("\nPART 3: cost.")
print(f"  training: {STEPS} steps x batch {BATCH} x (1 real + {K} imagined candidates) = "
      f"{STEPS * BATCH * (K + 1) / 1e6:.0f} M critic evaluations + {STEPS * BATCH * K / 1e6:.0f} M predictor calls; took {dt:.0f} s here")
print(f"  target refreshes: {STEPS // COPY_EVERY} -> news can travel back at most ~{STEPS // COPY_EVERY} pushes")
print(f"  planning: 300 plans x 10 steps x 5 rounds = 15000 critic calls per push per task")
