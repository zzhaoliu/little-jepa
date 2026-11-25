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
Run: PYTHONPATH=. python experiments/point_mass/td_critic.py"""
import time, numpy as np, torch
from experiments.point_mass.critic_hindsight import build, encode_source
from jepa.planning.critics import train_td, critic_net, TD_K, TD_STEPS, TD_COPY_EVERY, TD_BATCH

# moved to jepa/planning/costs.py + critics.py (2026-11-17); old names kept so every experiment still runs
K, STEPS, COPY_EVERY, BATCH = TD_K, TD_STEPS, TD_COPY_EVERY, TD_BATCH
train_critic_td = train_td


def round0(seed):
    """The round-0 agent of E28/E29 (build + TD critic on walks), cached in out/cache/ after the
    first call: same seed -> same weights, so later experiments load it instead of retraining
    (~3-4 min per seed). The 30k frames are re-made from the world seed (1 s; too big to store)
    and checked against the stored pushes. -> world, agent, critic_td, keep (frames, pushes, walks)."""
    import os
    from jepa.worlds.point_mass import PointMassWorld
    from jepa.data.random_walks import data_maker
    from jepa.models.encoders import Encoder
    from jepa.models.predictors import Predictor
    from jepa.planning.cem import CEM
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
    critic = critic_net()
    critic.load_state_dict(c["critic"])
    return world, agent, critic, dict(frames=frames, pushes=pushes, walks=c["walks"])


if __name__ == "__main__":
    from jepa.evaluation.reaching import report
    from experiments.point_mass.critic_hindsight import train_critic
    from experiments.point_mass.self_data import run, eval_start, eval_goal, wall_goal
    from jepa.evaluation.reaching import score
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
