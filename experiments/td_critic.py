"""TD critic: "pushes to go" learned by the STEP RULE, model-based best next push.

Same network and the same data as the E13 critic: V(z_here, z_goal) -> pushes to go. Only the
training rule changes. One example = a recorded moment i, its real next moment i+1, and a goal
moment j >= i of the same recording (a still moment, known from my own pushes, as E13).
  target = 0                                   if i == j (I am at the goal moment itself)
  target = 1 + min over candidates of V_slow(candidate, z_goal)    otherwise
  candidates = the REAL next z (what happened) + K imagined next z: predictor(z_i, push) for
               the zero push ("stay") and K-1 random pushes.
V_slow = a copy of the critic, refreshed every COPY_EVERY steps (targets don't chase themselves).
Loss: plain squared error (the min already leans low; no asymmetric loss).
Why it can learn from own episodes (E27): a dot loitering at the goal has "stay" among its
candidates, so its target is ~1 + 0, not the waiting time j - i.

E28 (sanity check, run as main): walks only, round-0 agent (E13), 5 seeds. TD vs E13 critic on
the same encoder, predictor and tasks (paired). Pass if mean reached is within 2 points of E13
and no seed falls below 80%.
Run: PYTHONPATH=. python experiments/td_critic.py"""
import time, numpy as np, torch
from experiments.critic_hindsight import build, encode_source

K, STEPS, COPY_EVERY, BATCH = 8, 20000, 400, 1024


def train_critic_td(world, enc, predictor, walks, seed=0, verbose=True, extra=None, extra_frac=0.5,
                    log=None, on_copy=None):
    """-> critic (same shape as E13's). extra: optional own episodes (states, pushes) with rests."""
    torch.manual_seed(seed)
    sources = []
    for st, ac in [walks] + ([extra] if extra is not None else []):
        z, zg, gw, gt = encode_source(world, enc, st, ac)
        sources.append((z, zg, gw, gt))
    low, high = torch.from_numpy(world.action_low), torch.from_numpy(world.action_high)

    def draw(source, n):
        z, zg, gw, gt = source
        k = torch.randint(0, len(gw), (n,))
        w, j = gw[k], gt[k]
        i = (torch.rand(n) * (j + 1).float()).long()                  # 0 <= i <= j
        nxt = torch.clamp(i + 1, max=z.shape[1] - 1)                   # real next moment (unused if i == j)
        return z[w, i], z[w, nxt], zg[w, j], (i == j)

    def batch(n):
        if len(sources) == 1:
            return draw(sources[0], n)
        m = int(n * extra_frac)
        a, b = draw(sources[0], n - m), draw(sources[1], m)
        return tuple(torch.cat([x, y]) for x, y in zip(a, b))

    def net():
        return torch.nn.Sequential(torch.nn.Linear(32, 128), torch.nn.ReLU(),
                                   torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))
    critic, slow = net(), net()
    slow.load_state_dict(critic.state_dict())
    opt = torch.optim.Adam(critic.parameters(), 1e-3)
    V = lambda c, z, g: c(torch.cat([z, g], 1)).squeeze(1)
    for step in range(STEPS):
        zh, zn, g, at_goal = batch(BATCH)
        with torch.no_grad():
            pushes = low + (high - low) * torch.rand(K, BATCH, 2)
            pushes[0] = 0                                               # "stay" is always a candidate
            cands = [zn] + [predictor(zh, pushes[k]) for k in range(K)]
            best = torch.stack([V(slow, c, g) for c in cands]).min(0).values.clamp(min=0)
            target = torch.where(at_goal, torch.zeros_like(best), 1 + best)
        loss = ((V(critic, zh, g) - target) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % COPY_EVERY == 0:
            slow.load_state_dict(critic.state_dict())
            if log is not None:
                log.append((step + 1, loss.item(), target.mean().item()))
            if on_copy is not None:
                on_copy(step + 1, critic)                               # e.g. snapshots for teaching
    if verbose:
        zh, zn, g, at_goal = batch(20000)
        with torch.no_grad():
            p = V(critic, zh, g)
        print(f"  seed {seed}: TD critic mean prediction {p.mean():.1f} pushes, at the goal itself "
              f"{p[at_goal].mean():.2f}, last loss {loss.item():.2f}", flush=True)
    return critic


def round0(seed):
    """The round-0 agent of E28/E29 (build + TD critic on walks), cached in out/cache/ after the
    first call: same seed -> same weights, so later experiments load it instead of retraining
    (~3-4 min per seed). The 30k frames are re-made from the world seed (1 s; too big to store)
    and checked against the stored pushes. -> world, agent, critic_td, keep (frames, pushes, walks)."""
    import os
    from jepa.world import PointMassWorld
    from jepa.data import data_maker
    from jepa.brain import Encoder, Predictor, CEM
    from jepa.agent import Agent
    path = f"out/cache/r0_seed{seed}.pt"
    if not os.path.exists(path):
        keep = {}
        world, agent, _ = build(seed, verbose=False, keep=keep)
        critic = train_critic_td(world, agent.encoder, agent.predictor, keep["walks"], seed, verbose=False)
        os.makedirs("out/cache", exist_ok=True)
        torch.save(dict(enc=agent.encoder.state_dict(), pred=agent.predictor.state_dict(),
                        critic=critic.state_dict(), pushes=keep["pushes"], walks=keep["walks"],
                        rng=world.rng.bit_generator.state), path)
        return world, agent, critic, keep
    c = torch.load(path, weights_only=False)
    world = PointMassWorld(seed=seed)
    frames, pushes, _ = data_maker(world, 30000, n_pushes=2)
    assert np.array_equal(pushes, c["pushes"]), "data_maker changed: delete out/cache/"
    world.rng.bit_generator.state = c["rng"]                     # as if explore() had run
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
    agent.encoder.load_state_dict(c["enc"]); agent.predictor.load_state_dict(c["pred"])
    critic = torch.nn.Sequential(torch.nn.Linear(32, 128), torch.nn.ReLU(),
                                 torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))
    critic.load_state_dict(c["critic"])
    return world, agent, critic, dict(frames=frames, pushes=pushes, walks=c["walks"])


if __name__ == "__main__":
    from jepa.eval import report
    from experiments.critic_hindsight import train_critic
    from experiments.self_data import run, eval_start, eval_goal, wall_goal
    from jepa.eval import score
    rows = {"E13 critic": [], "TD critic": []}
    for seed in [0, 1, 2, 3, 4]:
        t = time.time(); keep = {}
        world, agent, critic13 = build(seed, verbose=False, keep=keep)
        log = []
        critic_td = train_critic_td(world, agent.encoder, agent.predictor, keep["walks"], seed, log=log)
        # agreement on the walks' own examples: how do the two critics' numbers compare?
        z, zg, gw, gt = encode_source(world, agent.encoder, *keep["walks"])
        k = torch.randint(0, len(gw), (20000,), generator=torch.Generator().manual_seed(1))
        w, j = gw[k], gt[k]; i = (torch.rand(20000, generator=torch.Generator().manual_seed(2)) * (j + 1).float()).long()
        with torch.no_grad():
            a = critic13(torch.cat([z[w, i], zg[w, j]], 1)).squeeze(1)
            b = critic_td(torch.cat([z[w, i], zg[w, j]], 1)).squeeze(1)
        lab = (j - i).float()
        print(f"           label j-i mean {lab.mean():.1f} | E13 mean {a.mean():.1f} | TD mean {b.mean():.1f} | "
              f"corr(E13, TD) {np.corrcoef(a.numpy(), b.numpy())[0, 1]:.2f} | TD > label in {(b > lab + 0.5).float().mean():.0%}", flush=True)
        for name, c in [("E13 critic", critic13), ("TD critic", critic_td)]:
            o = run(agent, c, eval_start, eval_goal, world, measure=True)
            s = score(o["final"], eval_start, eval_goal)
            f = o["final"]; d = np.linalg.norm(f[:, :2] - eval_goal[:, :2], axis=1)
            s["_wall_pins"] = (((f[:, :2] <= 0) | (f[:, :2] >= 1)).any(1) & (d >= 0.05))[wall_goal].mean()
            rows[name].append(s)
            print(f"  seed {seed} {name}: reached {s['all'][0]:5.1%}  still {s['reached AND still (of all)'][0]:5.1%}  "
                  f"wall-goal pins {s['_wall_pins']:5.1%}", flush=True)
        print(f"  ({time.time() - t:.0f}s)", flush=True)
    for name, ss in rows.items():
        print(f"\n{name}: reached {np.mean([s['all'][0] for s in ss]) * 100:.1f}% "
              f"(per seed {' / '.join(f'{s['all'][0] * 100:.1f}' for s in ss)}), "
              f"still {np.mean([s['reached AND still (of all)'][0] for s in ss]) * 100:.1f}%, "
              f"wall-goal pins {np.mean([s['_wall_pins'] for s in ss]) * 100:.1f}%")
    a = np.array([s["all"][0] for s in rows["E13 critic"]]) * 100
    b = np.array([s["all"][0] for s in rows["TD critic"]]) * 100
    ok = abs(b.mean() - a.mean()) <= 2 or b.mean() > a.mean()
    print(f"\nSANITY RULE: TD - E13 = {b.mean() - a.mean():+.1f} points (need >= -2), lowest TD seed {b.min():.1f}% "
          f"(need >= 80) -> {'PASS' if ok and b.min() >= 80 else 'FAIL'}")
    for name, ss in rows.items():
        report(name, ss)
