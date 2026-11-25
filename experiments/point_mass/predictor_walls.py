"""E15: is the predictor's imagination worse AT the wall? And does more data or more training fix it?
Test set (fixed, world seed 999, same for every model): true transitions
  s_prev --push a0--> s0 --push a1--> s1
  real:     z1  = encoder(frames s0, s1, push a1)
  imagined: z1' = predictor(encoder(frames s_prev, s0, push a0), a1)
Error in WORLD units: a linear probe z -> (x, y), fit on real z. Reported per category of s0:
  open (> 0.1 from walls), near wall (< 0.1, not touching), ON wall pushing INTO it, ON wall
  pushing AWAY. probe(real) = how well the probe itself reads position (the floor);
  probe(imagined) = imagination error. Compare with REACHED = 0.05.
Grid: records {30k, 120k} x training steps {3k, 12k}, 5 seeds each.
Run: PYTHONPATH=. python experiments/point_mass/predictor_walls.py"""
import time, numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.data.random_walks import data_maker, batches
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent

N_TEST = 40000
SEEDS = [0, 1, 2, 3, 4]
GRID = [(30000, 3000), (30000, 12000), (120000, 3000), (120000, 12000)]


def transitions(world, n):
    s_prev, a0 = world.sample_states(n), world.sample_actions(n)
    s0 = s_prev
    for _ in range(world.ticks_per_act):
        s0 = world.step(s0, a0)
    a1, s1 = world.sample_actions(n), s0
    for _ in range(world.ticks_per_act):
        s1 = world.step(s1, a1)
    return s_prev, a0, s0, a1, s1


def categories(s0, a1):
    on = (s0[:, :2] <= 0) | (s0[:, :2] >= 1)                      # (n, 2) touching, per axis
    into = (on & (((s0[:, :2] <= 0) & (a1 < 0)) | ((s0[:, :2] >= 1) & (a1 > 0)))).any(1)
    wall_d = np.minimum(s0[:, :2], 1 - s0[:, :2]).min(1)
    return {"open": wall_d > 0.1, "near wall": (wall_d <= 0.1) & ~on.any(1),
            "ON wall, push INTO": on.any(1) & into, "ON wall, push AWAY": on.any(1) & ~into}


def obs(world, a, b, push):
    return (torch.from_numpy(np.stack([world.render(a), world.render(b)], 1)),
            torch.from_numpy(push.astype(np.float32)))


test_world = PointMassWorld(seed=999)
s_prev, a0, s0, a1, s1 = transitions(test_world, N_TEST)
cats = categories(s0, a1)
print("test transitions per category: " + ", ".join(f"{k} {v.sum()}" for k, v in cats.items()))

rows = {}
for n_rec, steps in GRID:
    for seed in SEEDS:
        t = time.time()
        torch.manual_seed(seed)
        world = PointMassWorld(seed=seed)
        frames, pushes, states = data_maker(world, n_rec)
        touch = ((states[:, 1, :2] <= 0) | (states[:, 1, :2] >= 1)).any(1).mean()
        agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high)
        agent.train(batches(frames, pushes, batch_size=256), steps=steps, verbose=False)
        del frames
        with torch.no_grad():
            z0 = torch.cat([agent.encoder(*obs(world, s_prev[i:i + 4000], s0[i:i + 4000], a0[i:i + 4000]))
                            for i in range(0, N_TEST, 4000)])
            z1 = torch.cat([agent.encoder(*obs(world, s0[i:i + 4000], s1[i:i + 4000], a1[i:i + 4000]))
                            for i in range(0, N_TEST, 4000)])
            z1_imag = agent.predictor(z0, torch.from_numpy(a1.astype(np.float32)))
        # linear probe z -> (x, y), fit on the real z of half the test set, scored on the other half
        X = torch.cat([z1, torch.ones(N_TEST, 1)], 1)
        fit = np.arange(N_TEST) % 2 == 0
        W = torch.linalg.lstsq(X[fit], torch.from_numpy(s1[fit, :2])).solution
        err_real = (X @ W - torch.from_numpy(s1[:, :2])).norm(dim=1).numpy()
        err_imag = (torch.cat([z1_imag, torch.ones(N_TEST, 1)], 1) @ W
                    - torch.from_numpy(s1[:, :2])).norm(dim=1).numpy()
        for k, m in cats.items():
            m = m & ~fit
            rows.setdefault((n_rec, steps, k), []).append((np.median(err_real[m]), np.median(err_imag[m])))
        print(f"  {n_rec // 1000:4d}k records, {steps:5d} steps, seed {seed}: "
              f"{touch:.1%} of training records touch a wall  ({time.time() - t:.0f}s)")

print("\nmedian position error in world units (REACHED = 0.05), mean ± std over 5 seeds")
print(f"  {'records':>8s} {'steps':>6s}  {'category':20s} {'probe(real) floor':>18s} {'probe(imagined)':>18s}")
for (n_rec, steps, k), v in rows.items():
    v = np.array(v)
    print(f"  {n_rec // 1000:7d}k {steps:6d}  {k:20s} {v[:, 0].mean():10.3f} ± {v[:, 0].std():.3f}"
          f" {v[:, 1].mean():10.3f} ± {v[:, 1].std():.3f}")
