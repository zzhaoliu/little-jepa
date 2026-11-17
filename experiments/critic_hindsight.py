"""E13: critic on z with HINDSIGHT labels (no latent threshold), no self-stop, 3 seeds.
Goal = "there AND still". Stillness by construction: exploration walks sometimes REST
(3 zero pushes in a row); friction leaves <= 0.5 * 0.33^3 ~ 0.02 speed. Only rest moments
can be goals. The agent knows it rested from its own pushes: no threshold anywhere.
Label for (moment i, goal moment j >= i) of the same walk = j - i pushes.
No self-stop: arrive_dist = 0, the 40-push budget ends every episode (both rows).
Run: PYTHONPATH=. python experiments/critic_hindsight.py"""
import time, numpy as np, torch
from jepa.world import PointMassWorld
from jepa.data import data_maker, batches
from jepa.brain import Encoder, Predictor, CEM
from jepa.agent import Agent
from jepa.eval import make_tasks, run_episodes, score, report

T, N_WALKS, P_REST, REST = 30, 3000, 0.15, 3
start, goal = make_tasks(200)


def explore(world):
    """Random walks with rests. -> states (W, T+1, 4), pushes (W, T, 2)."""
    s = world.sample_states(N_WALKS); states, acts = [s], []
    rest_left = np.zeros(N_WALKS, int)
    for _ in range(T):
        rest_left[(rest_left == 0) & (world.rng.random(N_WALKS) < P_REST)] = REST
        a = world.sample_actions(N_WALKS)
        a[rest_left > 0] = 0
        rest_left = np.maximum(rest_left - 1, 0)
        for _ in range(world.ticks_per_act):
            s = world.step(s, a)
        states.append(s); acts.append(a)
    return np.stack(states, 1), np.stack(acts, 1)


def build(seed, verbose=True, n_pushes=2, n_records=30000, predictor=None, keep=None, **world_kwargs):
    """Train JEPA + hindsight critic for one seed. -> world, agent (no self-stop), critic.
    n_pushes: pushes per training record (2 = one-step training; 3 = 2-step chain, E23).
    n_records: training records (E23a keeps total frames equal: 7500 x 12 = 30000 x 3).
    predictor: a function () -> predictor; default Predictor(16) (E24: an ensemble).
    keep: a dict; if given, filled with the JEPA data (frames, pushes) and the walks (E26).
    world_kwargs: e.g. res=64, blob_px=2 (E16)."""
    torch.manual_seed(seed)
    world = PointMassWorld(seed=seed, **world_kwargs)
    frames, pushes, _ = data_maker(world, n_records, n_pushes=n_pushes)
    agent = Agent(Encoder(world.res, 16), (predictor or (lambda: Predictor(16)))(), CEM(), world.action_low, world.action_high,
                  arrive_dist=0.0)                          # never "arrived": no self-stop
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    walks = explore(world)
    critic = train_critic(world, agent.encoder, walks, seed, verbose)
    if keep is not None:
        keep.update(frames=frames, pushes=pushes, walks=walks)
    return world, agent, critic


def encode_source(world, enc, states, acts):
    """One hindsight source (walks or episodes with rests): states (W, T+1, 4), pushes (W, T, 2)
    -> z (W, T, D) moments, zg (W, T, D) goal latents, gw, gt = goal moments (walk, moment - 1)."""
    W, T = acts.shape[:2]
    imgs = torch.from_numpy(np.stack([world.render(x) for x in states.transpose(1, 0, 2)], 1))  # (W, T+1, res, res)
    acts_t = torch.from_numpy(acts)
    with torch.no_grad():
        # moment t (1..T): frames (t-1, t) + the push between them
        z = torch.stack([enc(imgs[:, t - 1:t + 1], acts_t[:, t - 1]) for t in range(1, T + 1)], 1)
        # goal format = deployment format: the frame twice, zero push ("there, still")
        zg = torch.stack([enc(torch.stack([imgs[:, t], imgs[:, t]], 1), torch.zeros(W, 2))
                          for t in range(1, T + 1)], 1)    # (W, T, D), index t-1
    # goal moments: the last REST pushes were all zero (known from the agent's own pushes)
    zero = torch.from_numpy((acts == 0).all(2))           # (W, T): push t-1 was zero
    ok = torch.zeros_like(zero)
    for t in range(REST, T + 1):
        ok[:, t - 1] = zero[:, t - REST:t].all(1)
    gw, gt = ok.nonzero(as_tuple=True)                    # gt = j - 1
    return z, zg, gw, gt


def train_critic(world, enc, walks, seed=0, verbose=True, extra=None, extra_frac=0.5):
    """Hindsight critic on the map of encoder `enc`, from exploration walks (explore()).
    extra: optional second source (states, pushes) with rests, e.g. the agent's own episodes
    (E27); extra_frac of every batch is drawn from it, so its few goal moments are not drowned.
    -> critic: (z_here, z_goal) concatenated (N, 32) -> pushes to go (N, 1)."""
    states, acts = walks
    z, zg, gw, gt = encode_source(world, enc, states, acts)
    speed = np.linalg.norm(states[gw.numpy(), gt.numpy() + 1, 2:], axis=1)   # answer key: check only
    if verbose: print(f"  seed {seed}: {len(gw)} goal moments, speed there: max {speed.max():.3f}, "
          f"mean {speed.mean():.4f} (still = < 0.05)")
    src = [(z, zg, gw, gt)]
    if extra is not None:
        src.append(encode_source(world, enc, *extra))

    def draw(source, n):
        z, zg, gw, gt = source
        k = torch.randint(0, len(gw), (n,))
        w, j = gw[k], gt[k]
        i = (torch.rand(n) * (j + 1).float()).long()       # 0 <= i <= j (indices of moments)
        return z[w, i], zg[w, j], (j - i).float()

    def batch(n):
        if len(src) == 1:
            return draw(src[0], n)
        m = int(n * extra_frac)
        a, b = draw(src[0], n - m), draw(src[1], m)
        return tuple(torch.cat([x, y]) for x, y in zip(a, b))

    critic = torch.nn.Sequential(torch.nn.Linear(32, 128), torch.nn.ReLU(),
                                 torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))
    opt = torch.optim.Adam(critic.parameters(), 1e-3)
    for _ in range(5000):
        zh, g, k = batch(1024)
        err = k - critic(torch.cat([zh, g], 1)).squeeze(1)
        loss = (torch.where(err < 0, 0.9, 0.1) * err ** 2).mean()   # asymmetric: leans low
        opt.zero_grad(); loss.backward(); opt.step()
    zh, g, k = batch(20000)
    with torch.no_grad():
        p = critic(torch.cat([zh, g], 1)).squeeze(1)
    if verbose: print(f"           mean label {k.mean():.1f} pushes, mean prediction {p.mean():.1f}, "
          f"at the goal itself (label 0) predicts {p[k == 0].mean():.2f}")
    return critic


def experiment(seed):
    world, agent, critic = build(seed)
    base = score(run_episodes(agent, start, goal), start, goal)
    agent.planner = CEM(cost=lambda zz, gg: critic(torch.cat([zz, gg], 1)).squeeze(1))
    crit = score(run_episodes(agent, start, goal), start, goal)
    print(f"           Euclidean {base['all'][0]:.1%} -> critic {crit['all'][0]:.1%}")
    return base, crit


if __name__ == "__main__":
    results = []
    for seed in [0, 1, 2]:
        t = time.time(); results.append(experiment(seed)); print(f"  ({time.time() - t:.0f}s)")
    report("LEARNED + Euclidean latent cost, no self-stop", [r[0] for r in results])
    report("LEARNED + hindsight critic, no self-stop", [r[1] for r in results])
