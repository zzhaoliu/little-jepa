"""E41: the predictor near the goal. (1) Measure where its imagination is wrong, under the
planner's own pushes; (2) one-change sweep of training length and widths. Two-Room round 0, 5 seeds.

World models (one change each from the E30 N100 base):
  BASE    E30 N100 (JEPA 3000 steps, encoder hidden 256, predictor hidden 128); critic = E38's saved R
  STEPS4  JEPA 12000 steps
  PRED4   predictor hidden 512
  ENC4    encoder hidden 1024
Each variant gets its own TD rest-recipe critic (same walks, 20k steps), as R was made.
Measurement (every model, on its own 200-task episodes): at every push, the planner's chosen
10-push plan is imagined by the predictor AND executed by the true physics from the true state.
Position error = |probe(imagined z_k) - true position_k| in world units, k = 1 and 10, where the
probe is a linear readout z -> (x, y) fitted on that model's own encodings of random states.
Floor = the probe's own error on true encodings. Binned by the CURRENT state: near the goal
(< 0.15) vs far, and slow (< 0.05) vs moving.
Rules (docs/experiments/, E41, set before running), mean over 5 seeds:
  FIXES NEAR MISSES   variant's near-goal failures (near miss + not settled, % of tests) <= half
                      of BASE's (15.2%), AND lower than BASE in >= 4 of 5 seeds
  NO HARM             variant reached >= BASE reached - 2
Run one seed:  PYTHONPATH=. python experiments/two_room/predictor_near_goal.py SEED   (out/e41_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/two_room/predictor_near_goal.py summary"""
import sys, json, time, numpy as np, torch
torch.set_num_threads(1)
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.planning.critics import train_td, critic_net
from experiments.two_room.two_room_r0 import TR, tr_start, tr_goal
from experiments.two_room.swap_near_miss import classify
from experiments.two_room.failure_analysis import OUTCOMES

STEPS, H = 40, 10
VARIANTS = {"BASE": dict(), "STEPS4": dict(jepa_steps=12000), "PRED4": dict(pred_hidden=512), "ENC4": dict(enc_hidden=1024)}


def build(seed, jepa_steps=3000, pred_hidden=128, enc_hidden=256):
    torch.manual_seed(seed)                                          # = E30 N100 when defaults
    world = TR(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16, hidden=enc_hidden), Predictor(16, hidden=pred_hidden), CEM(),
                  world.action_low, world.action_high, arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=jepa_steps, verbose=False)
    walks = walks_with_rests(world, 3000)
    return world, agent, walks


def probe(agent, n=6000, seed=99):
    """Linear readout z -> (x, y), fitted on this encoder's encodings of random records."""
    w = TR(seed=seed)
    f, p, s = data_maker(w, n)
    with torch.no_grad():
        z = agent.encoder(torch.from_numpy(f[:, 1:]), torch.from_numpy(p[:, 1])).numpy()   # frames B, C + the push between them
    Z = np.hstack([z, np.ones((n, 1))]); W = np.linalg.lstsq(Z, s[:, 2, :2], rcond=None)[0]
    floor = float(np.linalg.norm(Z @ W - s[:, 2, :2], axis=1).mean())
    return (lambda zz: np.hstack([zz, np.ones((len(zz), 1))]) @ W), floor


def play_and_measure(agent, critic, read):
    """200-task episodes (as E30). At every push: imagined vs real positions along the chosen plan."""
    C = lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1)
    planner = CEM(cost=C)
    torch.manual_seed(0)
    env = TR()
    frames = env.reset(len(tr_start), start=tr_start)
    agent.reset(len(tr_start)); agent.receive_goal(env.render(tr_goal))
    phys = TR(seed=0)
    err1, err10, near, slow = [], [], [], []
    with torch.no_grad():
        for _ in range(STEPS):
            agent.observe(frames)
            s = env.true_state()
            push = planner(agent._z_now, agent._z_goal, agent.predictor, agent.low, agent.high)
            plan = planner.last_plan                                  # (n, H, 2)
            z, st = agent._z_now, s.copy()
            for k in range(H):
                a = plan[:, k]
                z = agent.predictor(z, a)
                for _ in range(phys.ticks_per_act):
                    st = phys.step(st, a.numpy())
                if k == 0:
                    err1.append(np.linalg.norm(read(z.numpy()) - st[:, :2], axis=1))
            err10.append(np.linalg.norm(read(z.numpy()) - st[:, :2], axis=1))
            near.append(np.linalg.norm(s[:, :2] - tr_goal[:, :2], axis=1) < 0.15)
            slow.append(np.linalg.norm(s[:, 2:], axis=1) < 0.05)
            agent.last_push = push
            frames = env.respond(push.numpy())
    E1, E10, NR, SL = (np.stack(x) for x in (err1, err10, near, slow))
    m = {}
    for name, mask in {"near goal": NR, "far": ~NR, "near & slow": NR & SL, "near & moving": NR & ~SL}.items():
        m[name] = dict(err1=float(E1[mask].mean()), err10=float(E10[mask].mean()), n=int(mask.sum()))
    return env.true_state(), m


def one_seed(seed):
    res = {}
    for name, kw in VARIANTS.items():
        t = time.time()
        world, agent, walks = build(seed, **kw)
        if name == "BASE":
            critic = critic_net(); critic.load_state_dict(torch.load(f"out/cache/e38/seed{seed}_R.pt"))
        else:
            critic = train_td(world, agent.encoder, agent.predictor, walks, seed, verbose=False)
            torch.save(critic.state_dict(), f"out/cache/e38/seed{seed}_E41_{name}.pt")
        read, floor = probe(agent)
        final, m = play_and_measure(agent, critic, read)
        o = classify(final, tr_goal)
        r = {k: float((o == k).mean()) for k in OUTCOMES}
        r["reached"] = r["SUCCESS"] + r["NOT SETTLED"]
        r["near_goal_fail"] = r["NEAR MISS"] + r["NOT SETTLED"]
        r.update(probe_floor=floor, err=m, time=time.time() - t)
        res[name] = r
        print(f"seed {seed} {name:6s}: reached {r['reached']:.1%} success {r['SUCCESS']:.1%} near-goal fails {r['near_goal_fail']:.1%} | "
              f"err1 near {m['near goal']['err1']:.3f} far {m['far']['err1']:.3f} | err10 near {m['near goal']['err10']:.3f} "
              f"far {m['far']['err10']:.3f} | probe floor {floor:.3f} ({r['time']:.0f}s)", flush=True)
    json.dump(res, open(f"out/e41_seed{seed}.json", "w"))


def summary():
    R = [json.load(open(f"out/e41_seed{s}.json")) for s in range(5)]
    g = lambda v, f: np.array([r[v][f] for r in R]) * 100
    print("E41 SUMMARY (mean over 5 seeds, % of the 200 tests)")
    print(f"  {'variant':8s}" + "".join(f"{k[:11]:>12s}" for k in OUTCOMES) + f"{'reached':>9s}{'near-goal fail':>16s}")
    for v in VARIANTS:
        print(f"  {v:8s}" + "".join(f"{g(v, k).mean():12.1f}" for k in OUTCOMES) + f"{g(v, 'reached').mean():9.1f}{g(v, 'near_goal_fail').mean():16.1f}")
    print("\n  per seed near-goal fails: " + "; ".join(f"{v} " + "/".join(f"{x:.1f}" for x in g(v, 'near_goal_fail')) for v in VARIANTS))
    print("\n  imagined position error (world units) along the planner's chosen plan, by the CURRENT state")
    print(f"  {'variant':8s}{'bin':>15s}{'1 push':>9s}{'10 pushes':>11s}{'n':>8s}")
    for v in VARIANTS:
        for b in ["near goal", "far", "near & slow", "near & moving"]:
            e1 = np.mean([r[v]["err"][b]["err1"] for r in R]); e10 = np.mean([r[v]["err"][b]["err10"] for r in R])
            n = np.sum([r[v]["err"][b]["n"] for r in R])
            print(f"  {v:8s}{b:>15s}{e1:9.3f}{e10:11.3f}{n:8d}")
        print(f"  {v:8s}{'probe floor':>15s}{np.mean([r[v]['probe_floor'] for r in R]):9.3f}")
    b = g("BASE", "near_goal_fail")
    print()
    for v in ["STEPS4", "PRED4", "ENC4"]:
        x = g(v, "near_goal_fail"); won = int((x < b).sum())
        fix = x.mean() <= b.mean() / 2 and won >= 4
        harm = g(v, "reached").mean() >= g("BASE", "reached").mean() - 2
        print(f"  {v}: near-goal fails {x.mean():.1f} vs BASE {b.mean():.1f} (need <= {b.mean() / 2:.1f}), lower in {won}/5 "
              f"-> FIXES NEAR MISSES {'YES' if fix else 'NO'}; reached {g(v, 'reached').mean():.1f} vs {g('BASE', 'reached').mean():.1f} "
              f"-> NO HARM {'YES' if harm else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
