"""E20 (a look): how does the LEARNED 10-push imagination go wrong, at pinned states vs open?
States: PINNED = where E13 episodes end pinned (as E17/E19); OPEN = states of the same
episodes after 20 pushes that are > 0.15 from every wall (with their own goals).
From each state, K = 64 random 10-push plans (as CEM's first round: mean 0, std 0.5).
Each plan imagined twice: LEARNED (predictor, z after z) and REAL (true physics -> render
(previous frame, new frame) + push -> encoder). Per imagined step h = 1..10:
  drift     = position error of the imagined z (linear probe, world units)
  off-map   = distance from the imagined z to the NEAREST real z in a bank of 50k real
              encodings, divided by the same for held-out REAL z (1 = looks like a real z;
              >> 1 = in a gap of the map, no real state encodes there)
  flattery  = critic(imagined) - critic(real), pushes (negative = imagination looks better)
Selection (the "bad money" test): among the 64 plans, take the one with the best IMAGINED
total; where does it rank by REAL total? (1 = truly best, 64 = truly worst.)
Systematic? At pinned states: correlation between how much a plan pushes INTO the wall and
how much its imagined total flatters it.
Run: PYTHONPATH=. python experiments/point_mass/imagination_drift.py"""
import numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.planning.cem import CEM
from jepa.evaluation.reaching import make_tasks, REACHED
from experiments.point_mass.critic_hindsight import build

start, goal = make_tasks(200)
K, H = 64, 10


def enc_step(world, encoder, s_prev, s_new, push):
    f = torch.from_numpy(np.stack([world.render(s_prev), world.render(s_new)], 1))
    return encoder(f, torch.from_numpy(push.astype(np.float32)))


def stepk(world, s, a):
    for _ in range(world.ticks_per_act):
        s = world.step(s, a)
    return s.astype(np.float32)


stats = {g: {"drift": [], "offmap": [], "flat": [], "rank": []} for g in ["PINNED", "OPEN"]}
corr = []
for seed in [0, 1, 2, 3, 4]:
    world, agent, critic = build(seed, verbose=False)
    enc, pred = agent.encoder, agent.predictor
    C = lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1)
    agent.planner = CEM(cost=C)
    torch.manual_seed(0)

    # E13 episodes; keep the observation (prev state, state, push) after 20 and after 40 pushes
    env = PointMassWorld()
    frames = env.reset(len(start), start=start)
    agent.reset(len(start)); agent.receive_goal(env.render(goal))
    keep = {}
    for k in range(40):
        agent.observe(frames); prev = env.true_state()
        push = agent.plan()
        frames = env.respond(push)
        if k + 1 in (20, 40):
            keep[k + 1] = (prev, env.true_state(), np.asarray(push, np.float32))
    zg_all = agent._z_goal
    pv, fin, pu = keep[40]
    d = np.linalg.norm(fin[:, :2] - goal[:, :2], axis=1)
    pin = np.nonzero(((fin[:, :2] <= 0) | (fin[:, :2] >= 1)).any(1) & (d >= REACHED))[0]
    pv20, s20, pu20 = keep[20]
    opn = np.nonzero((np.minimum(s20[:, :2], 1 - s20[:, :2]).min(1) > 0.15))[0]

    # bank of real z (50k) + held-out real z, and a linear probe z -> (x, y)
    bw = PointMassWorld(seed=100 + seed)
    sp, a0 = bw.sample_states(55000), bw.sample_actions(55000)
    s0 = stepk(bw, sp, a0)
    with torch.no_grad():
        bank = torch.cat([enc_step(world, enc, sp[i:i + 5000], s0[i:i + 5000], a0[i:i + 5000])
                          for i in range(0, 55000, 5000)])
    held, bank, held_s, bank_s = bank[50000:], bank[:50000], s0[50000:], s0[:50000]
    X = torch.cat([bank, torch.ones(len(bank), 1)], 1)
    W = torch.linalg.lstsq(X, torch.from_numpy(bank_s[:, :2])).solution
    probe = lambda z: (torch.cat([z, torch.ones(len(z), 1)], 1) @ W).numpy()
    nn = lambda z: torch.cat([torch.cdist(z[i:i + 2000], bank).min(1).values for i in range(0, len(z), 2000)])
    nn_real = nn(held).median().item()

    for group, idx, (P0, S0, U0) in [("PINNED", pin, keep[40]), ("OPEN", opn, keep[20])]:
        if len(idx) == 0:
            continue
        n = len(idx)
        rng = np.random.default_rng(seed)
        plans = np.clip(rng.normal(0, 0.5, (n, K, H, 2)), -1, 1).astype(np.float32)
        flat_p = plans.reshape(n * K, H, 2)
        s = np.repeat(S0[idx], K, 0); sprev = np.repeat(P0[idx], K, 0)
        g = zg_all[idx].repeat_interleave(K, 0)
        tgt = np.repeat(goal[idx, :2], K, 0)
        with torch.no_grad():
            z_im = enc_step(world, enc, sprev, s, np.repeat(U0[idx], K, 0))
            tot_im, tot_re = torch.zeros(n * K), torch.zeros(n * K)
            for h in range(H):
                a = flat_p[:, h]
                z_im = pred(z_im, torch.from_numpy(a))
                s_new = stepk(world, s, a)
                z_re = enc_step(world, enc, s, s_new, a)
                s = s_new
                c_im, c_re = C(z_im, g), C(z_re, g)
                tot_im += c_im; tot_re += c_re
                stats[group]["drift"].append((h, np.median(np.linalg.norm(probe(z_im) - s[:, :2], axis=1))))
                stats[group]["offmap"].append((h, nn(z_im).median().item() / nn_real))
                stats[group]["flat"].append((h, (c_im - c_re).mean().item()))
        ti, tr = tot_im.view(n, K), tot_re.view(n, K)
        winner = ti.argmin(1)
        rank = (tr < tr[torch.arange(n), winner][:, None]).sum(1) + 1      # real rank of the imagined winner
        stats[group]["rank"].extend(rank.tolist())
        if group == "PINNED":
            ax = ((S0[idx, :2] <= 0) | (S0[idx, :2] >= 1)).argmax(1)
            side = np.where(S0[idx, ax] >= 1, 1.0, -1.0)
            into = (side[:, None, None] * plans[np.arange(n), :, :, ax]).mean(2)      # (n, K)
            flatter = (ti - tr).numpy()
            for i in range(n):
                corr.append(np.corrcoef(into[i], flatter[i])[0, 1])
    print(f"  seed {seed}: {len(pin)} pinned, {len(opn)} open states")

print("\nper imagined step h, mean over 5 seeds")
print(f"  {'h':>3s} | {'drift (world units)':>20s} | {'off-map (1 = real-like)':>24s} | {'flattery (pushes)':>18s}")
print(f"  {'':>3s} | {'PINNED':>9s} {'OPEN':>9s}  | {'PINNED':>11s} {'OPEN':>11s}  | {'PINNED':>8s} {'OPEN':>8s}")
for h in range(H):
    row = []
    for key in ["drift", "offmap", "flat"]:
        for grp in ["PINNED", "OPEN"]:
            row.append(np.mean([v for hh, v in stats[grp][key] if hh == h]))
    print(f"  {h + 1:3d} | {row[0]:9.3f} {row[1]:9.3f}  | {row[2]:11.2f} {row[3]:11.2f}  | {row[4]:+8.2f} {row[5]:+8.2f}")
for grp in ["PINNED", "OPEN"]:
    r = np.array(stats[grp]["rank"])
    print(f"\n{grp}: imagined-best plan's REAL rank among {K}: median {np.median(r):.0f}, "
          f"in the real top 5: {(r <= 5).mean():.0%}  (n = {len(r)} states)")
print(f"PINNED: correlation(push INTO the wall, imagined - real total): mean {np.nanmean(corr):+.2f} "
      f"over {len(corr)} states (negative = pressing plans are flattered)")
