"""E45: learn from my own episodes (the E32 loop) on the well-trained base (48k steps).
Does play still help, and does it fix the stuck-at-the-wall misses?

Round 0 = the 48k agent (E43 cache = E42 S48). Each round r = 1..3:
  SELF:    the round r-1 agent plays 200 TRAINING tasks (make_tasks seed 1000 + r; not the test
           tasks), 40 pushes each; episodes cut into records, added to the pool.
  CONTROL: the same number of RANDOM Two-Room records added instead (world seed 100 * seed + r).
  Both: JEPA retrained from scratch on the pool (same seed, WM_STEPS = 48k, lr 1e-3); TD critic
  retrained on the new map on the SAME walks. (As E32, with 48k instead of 3k steps.)
Measured on the 200 test tasks (CEM 300, seed 0, as E42-E44), every round and branch:
  success / reached (classify), far misses (end > 0.1 from the goal), wall-goal failures
  (goal 0.045-0.07 from a wall), and the chosen plan's imagined-vs-real 10-push end error
  while touching the inner wall (E44 look 11).
Rules (docs/experiments/, E45, set before running), at round 3, over 5 seeds:
  PLAY HELPS              SELF success - CONTROL success >= +2 points AND higher in >= 4 of 5 seeds
  FIXES FAR MISSES        SELF far misses <= half of round 0's (pooled) AND < CONTROL's
  WALL IMAGINATION BETTER SELF inner-wall-contact error <= 0.8 x round 0's AND < CONTROL's
Run one seed:  PYTHONPATH=. python experiments/two_room/play_48k.py SEED   (out/e45_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/two_room/play_48k.py summary"""
import sys, json, time, numpy as np, torch
torch.set_num_threads(1)
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent, WM_STEPS
from jepa.evaluation.reaching import make_tasks
from jepa.planning.critics import train_td
from experiments.point_mass.self_data import run
from experiments.two_room.two_room_r0 import TR, tr_start, tr_goal
from experiments.two_room.swap_failures_48k import build
from experiments.two_room.swap_near_miss import classify
from experiments.two_room.predictor_near_goal import probe
from experiments.two_room.contact_exploit import where, imagine_and_run
from experiments.two_room.state_critic import wall_dist

ROUNDS, REST = 3, 3


def train(seed, world, frames, pushes, walks):
    torch.manual_seed(seed)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, lr=1e-3, arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=WM_STEPS, verbose=False)
    return agent, train_td(world, agent.encoder, agent.predictor, walks, seed, verbose=False)


def measure(agent, critic, gw):
    """One replay of the 200 test tasks: outcomes + chosen-plan error while touching the inner wall."""
    read, _ = probe(agent)
    C = lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1)
    planner = CEM(cost=C)
    torch.manual_seed(0)
    env = TR(); frames = env.reset(len(tr_start), start=tr_start)
    agent.reset(len(tr_start)); agent.receive_goal(env.render(tr_goal))
    phys, w = TR(seed=0), TR(seed=0)
    errs = []
    with torch.no_grad():
        for _ in range(40):
            agent.observe(frames)
            s = env.true_state()
            push = planner(agent._z_now, agent._z_goal, agent.predictor, agent.low, agent.high)
            m = where(w, s) == 0
            if m.any():
                im, re = imagine_and_run(agent, read, phys, agent._z_now[m], s[m], planner.last_plan[m])
                errs.append(np.linalg.norm(im - re, axis=1))
            agent.last_push = push
            frames = env.respond(push.numpy())
    final = env.true_state()
    o = classify(final, tr_goal)
    d = np.linalg.norm(final[:, :2] - tr_goal[:, :2], axis=1)
    wall = (gw >= 0.045) & (gw < 0.07)
    e = np.concatenate(errs) if errs else np.array([])
    return dict(success=float((o == "SUCCESS").mean()), reached=float(((o == "SUCCESS") | (o == "NOT SETTLED")).mean()),
                far=int(((o != "SUCCESS") & (d > 0.1)).sum()), wall_fail=float((o[wall] != "SUCCESS").mean()),
                contact_err=float(e.mean()) if len(e) else None, contact_n=int(len(e)))


def one_seed(seed):
    t0 = time.time(); res = {}
    gw = np.array([wall_dist(p) for p in tr_goal[:, :2]])
    world = TR(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)              # = E42 S48's pool (same seed)
    agent, critic = build(seed)                               # round 0 = E43 cache
    walks = walks_with_rests(world, 3000)                     # = the walks its critic was trained on
    res["round 0"] = measure(agent, critic, gw)
    print(f"seed {seed} round 0: {res['round 0']}", flush=True)
    br = {b: dict(agent=agent, critic=critic, f=frames, p=pushes) for b in ["self", "control"]}
    for r in range(1, ROUNDS + 1):
        tr_s, tr_g = make_tasks(200, seed=1000 + r, world_cls=TR)
        for b, x in br.items():
            t = time.time()
            o = run(x["agent"], x["critic"], tr_s, tr_g, world, record=True, rest=REST)
            n_new = len(o["frames"])
            if b == "self":
                f_new, p_new = o["frames"], o["pushes"]
            else:
                f_new, p_new, _ = data_maker(TR(seed=100 * seed + r), n_new)
            x["f"] = np.concatenate([x["f"], f_new]); x["p"] = np.concatenate([x["p"], p_new])
            x["agent"], x["critic"] = train(seed, world, x["f"], x["p"], walks)
            name = f"{b} r{r}"
            res[name] = measure(x["agent"], x["critic"], gw); res[name]["pool"] = len(x["f"])
            print(f"seed {seed} {name}: {res[name]} ({time.time() - t:.0f}s)", flush=True)
            json.dump(res, open(f"out/e45_seed{seed}.json", "w"))
    print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)


def summary():
    R = [json.load(open(f"out/e45_seed{s}.json")) for s in range(5)]
    keys = ["round 0"] + [f"{b} r{r}" for r in range(1, ROUNDS + 1) for b in ["self", "control"]]
    print("E45 SUMMARY: play on the 48k base (mean over 5 seeds; far misses pooled over 1000 tests)")
    print(f"  {'':11s}{'success':>9s}{'reached':>9s}{'far misses':>12s}{'wall-goal fail':>16s}{'inner-wall err':>16s}{'pool':>8s}")
    for k in keys:
        if not all(k in r for r in R):
            continue
        g = lambda f: np.mean([r[k][f] for r in R])
        pool = f"{np.mean([r[k].get('pool', 30000) for r in R]):8.0f}"
        print(f"  {k:11s}{100 * g('success'):9.1f}{100 * g('reached'):9.1f}{sum(r[k]['far'] for r in R):12d}"
              f"{100 * g('wall_fail'):16.1f}{g('contact_err'):16.3f}{pool}")
    print("\n  per seed success:")
    for k in keys:
        if all(k in r for r in R):
            print(f"    {k:11s} " + " / ".join(f"{100 * r[k]['success']:.1f}" for r in R))
    s = np.array([r["self r3"]["success"] for r in R]) * 100; c = np.array([r["control r3"]["success"] for r in R]) * 100
    gap, won = s.mean() - c.mean(), int((s > c).sum())
    print(f"\n  PLAY HELPS: SELF r3 - CONTROL r3 = {gap:+.1f} (need >= +2), higher in {won}/5 (need >= 4) -> "
          f"{'YES' if gap >= 2 and won >= 4 else 'NO'}")
    f0, fs, fc = (sum(r[k]["far"] for r in R) for k in ["round 0", "self r3", "control r3"])
    print(f"  FIXES FAR MISSES: SELF r3 {fs} vs round 0 {f0} (need <= {f0 / 2:.1f}) and < CONTROL r3 {fc} -> "
          f"{'YES' if fs <= f0 / 2 and fs < fc else 'NO'}")
    e0, es, ec = (np.mean([r[k]["contact_err"] for r in R]) for k in ["round 0", "self r3", "control r3"])
    print(f"  WALL IMAGINATION BETTER: SELF r3 {es:.3f} vs round 0 {e0:.3f} (need <= {0.8 * e0:.3f}) and < CONTROL r3 {ec:.3f} -> "
          f"{'YES' if es <= 0.8 * e0 and es < ec else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
