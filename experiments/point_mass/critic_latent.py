"""E12: intrinsic cost + trained critic in LATENT space (pixels only), 3 seeds.
IC: arrived = |z - z_goal| < thr, z_goal = encoder(goal frame twice, zero push) = "there, still".
    thr = median latent distance between "still at p" and "still at p + 0.05" (one calibration).
TC: pushes until IC first says arrived, from random walks encoded by the frozen encoder.
Planner: CEM imagines with the learned predictor, scores with the critic.
Run: PYTHONPATH=. python experiments/point_mass/critic_latent.py"""
import time, numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.data.random_walks import data_maker, batches
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.evaluation.reaching import make_tasks, run_episodes, score, report

T, N_WALKS = 30, 3000
start, goal = make_tasks(200)


def still_obs(world, xy):
    s = np.hstack([xy, np.zeros_like(xy)]).astype(np.float32)
    f = torch.from_numpy(world.render(s))
    return torch.stack([f, f], 1), torch.zeros(len(s), 2)


def experiment(seed):
    torch.manual_seed(seed)
    world = PointMassWorld(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    enc = agent.encoder

    # calibrate the IC threshold: typical latent size of a 0.05 position offset, both still
    xy = world.rng.uniform(0.05, 0.95, (2000, 2))
    ang = world.rng.uniform(0, 2 * np.pi, 2000)
    with torch.no_grad():
        za = enc(*still_obs(world, xy))
        zb = enc(*still_obs(world, xy + 0.05 * np.stack([np.cos(ang), np.sin(ang)], 1)))
    thr = (za - zb).norm(dim=1).median().item()

    # explore: random walks -> pixel observations -> z (frozen encoder)
    s = world.sample_states(N_WALKS); states, acts = [s], []
    for _ in range(T):
        a = world.sample_actions(N_WALKS)
        for _ in range(world.ticks_per_act):
            s = world.step(s, a)
        states.append(s); acts.append(a)
    imgs = torch.from_numpy(np.stack([world.render(x) for x in states], 1))       # (W, T+1, res, res)
    acts = torch.from_numpy(np.stack(acts, 1))                                     # (W, T, 2)
    with torch.no_grad():
        # obs at moment t (t = 1..T): frames (t-1, t) + the push between them
        z = torch.stack([enc(imgs[:, t - 1:t + 1], acts[:, t - 1]) for t in range(1, T + 1)], 1)  # (W, T, D)
        zg = torch.stack([enc(torch.stack([imgs[:, t], imgs[:, t]], 1), torch.zeros(N_WALKS, 2))
                          for t in range(1, T + 1)], 1)                           # goal "there, still"
    usable = (z - zg).norm(dim=2) < thr          # pixel-only: the walk IS arrived at its own still-goal
    gw, gt = usable.nonzero(as_tuple=True)

    def batch(n):
        k = torch.randint(0, len(gw), (n,))
        w, j = gw[k], gt[k]
        i = (torch.rand(n) * (j + 1).float()).long()
        g = zg[w, j]
        arrived = ((z[w] - g[:, None]).norm(dim=2) < thr) & (torch.arange(T)[None] >= i[:, None])
        first = torch.where(arrived, torch.arange(T)[None], torch.full((n, T), 10 ** 6)).min(1).values
        return z[w, i], g, (first - i).float()

    critic = torch.nn.Sequential(torch.nn.Linear(32, 128), torch.nn.ReLU(),
                                 torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))
    opt = torch.optim.Adam(critic.parameters(), 1e-3)
    for _ in range(5000):
        zh, g, k = batch(1024)
        err = k - critic(torch.cat([zh, g], 1)).squeeze(1)
        loss = (torch.where(err < 0, 0.9, 0.1) * err ** 2).mean()   # asymmetric: overestimates cost 9x
        opt.zero_grad(); loss.backward(); opt.step()

    base = score(run_episodes(agent, start, goal), start, goal)
    agent.planner = CEM(cost=lambda zz, gg: critic(torch.cat([zz, gg], 1)).squeeze(1))
    crit = score(run_episodes(agent, start, goal), start, goal)
    print(f"  seed {seed}: thr {thr:.2f}, {len(gw)} usable goal moments | "
          f"Euclidean {base['all'][0]:.1%} -> critic {crit['all'][0]:.1%}")
    return base, crit


results = []
for seed in [0, 1, 2]:
    t = time.time(); results.append(experiment(seed)); print(f"  ({time.time() - t:.0f}s)")
report("LEARNED + Euclidean latent cost (as E10)", [r[0] for r in results])
report("LEARNED + latent IC + critic", [r[1] for r in results])
