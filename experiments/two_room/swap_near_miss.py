"""E40: swap test on the near-goal failures. Which part makes the newborn miss by a hair?

Agent: E30 N100 (the newborn's world model + TD rest-recipe critic; the critic is E38's saved R,
identical to E30's). Two-Room, 5 seeds.
TARGET tasks per seed: those that ended as NEAR MISS or NOT SETTLED in E30 (failure analysis).
CONTROL tasks per seed: 15 random tasks that ended as SUCCESS (do the swaps break successes?).
Each task is replayed in full (40 pushes) under each variant; only the named part changes:
  BASE    learned imagination, CEM 300 samples (must reproduce E30's outcome on every task)
  RESEED  as BASE, CEM randomness seeded 1 instead of 0 (how many outcomes flip by chance)
  BIG     learned imagination, CEM 1200 samples, 120 elites (search precision)
  TRUE    true physics imagines (frames re-encoded by the same encoder, scored by the same critic)
  TRUE+BIG  true physics, 600 samples, 60 elites (exact imagination AND stronger search)
Outcome per task: SUCCESS / NOT SETTLED / INNER-WALL PIN / OUTER-WALL PIN / NEAR MISS / FAR MISS.
Rules (docs/experiments/, E40, set before running), pooled over the 5 seeds, on TARGET tasks:
  fix rate = share of target tasks that end as SUCCESS. chance = RESEED's fix rate.
  PREDICTOR IS A CAUSE   TRUE fixes >= 50% AND >= chance + 25 points
  SEARCH IS A CAUSE      BIG fixes  >= 50% AND >= chance + 25 points
  CRITIC IS THE MAIN CAUSE  TRUE+BIG fixes < 50% (exact imagination + stronger search leave most)
Run one seed:  PYTHONPATH=. python experiments/two_room/swap_near_miss.py SEED   (out/e40_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/two_room/swap_near_miss.py summary"""
import sys, json, numpy as np, torch
torch.set_num_threads(1)
from jepa.data.random_walks import data_maker, batches
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.planning.critics import critic_net
from experiments.two_room.two_room_r0 import TR, tr_start, tr_goal
from experiments.point_mass.swap_imagination import TrueImagination
from experiments.two_room.failure_analysis import outcomes, OUTCOMES

STEPS = 40
VARIANTS = {"BASE": (False, 300, 30, 0), "RESEED": (False, 300, 30, 1), "BIG": (False, 1200, 120, 0),
            "TRUE": (True, 300, 30, 0), "TRUE+BIG": (True, 600, 60, 0)}


def classify(final, goal):
    """Same outcome rules as experiments/two_room/failure_analysis.py, from final true states."""
    w = TR(seed=0)
    d = np.linalg.norm(final[:, :2] - goal[:, :2], axis=1)
    hit = d < 0.05
    near_inner = np.zeros(len(final), bool)
    for dx, dy in [(0.005, 0), (-0.005, 0), (0, 0.005), (0, -0.005)]:
        near_inner |= w.in_solid(final[:, :2] + np.array([dx, dy]))
    p = dict(reached=hit, still=hit & (np.linalg.norm(final[:, 2:], axis=1) < 0.05),
             inner_pin=near_inner & ~hit, outer_pin=((final[:, :2] <= 0) | (final[:, :2] >= 1)).any(1) & ~hit, dist=d)
    return outcomes(p)[0]


def play(agent, critic, start, goal, true_im, samples, elites, cem_seed):
    C = lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1)
    if true_im:
        planner = CEM(n_samples=samples, n_elites=elites, cost=lambda zr, g: C(zr[:, 4:], g))
        imag = TrueImagination(TR(seed=0), agent.encoder)
    else:
        planner = CEM(n_samples=samples, n_elites=elites, cost=C)
    torch.manual_seed(cem_seed)
    env = TR()
    frames = env.reset(len(start), start=start)
    agent.reset(len(start)); agent.receive_goal(env.render(goal))
    with torch.no_grad():
        for _ in range(STEPS):
            agent.observe(frames)
            if true_im:
                zr = torch.cat([torch.from_numpy(env.true_state()), agent._z_now], 1)
                push = planner(zr, agent._z_goal, imag, agent.low, agent.high)
            else:
                push = planner(agent._z_now, agent._z_goal, agent.predictor, agent.low, agent.high)
            agent.last_push = push
            frames = env.respond(push.numpy())
    return env.true_state()


def one_seed(seed):
    torch.manual_seed(seed)                                         # = E30 N100
    world = TR(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    critic = critic_net(); critic.load_state_dict(torch.load(f"out/cache/e38/seed{seed}_R.pt"))
    e30 = outcomes(json.load(open(f"out/e30_seed{seed}.json"))["N100"]["_per_task"])[0]
    target = np.where((e30 == "NEAR MISS") | (e30 == "NOT SETTLED"))[0]
    succ = np.where(e30 == "SUCCESS")[0]
    control = np.random.default_rng(seed).choice(succ, size=min(15, len(succ)), replace=False)
    res = {"target": target.tolist(), "control": control.tolist(), "e30": e30[np.r_[target, control]].tolist()}
    base_all = classify(play(agent, critic, tr_start, tr_goal, False, 300, 30, 0), tr_goal)
    res["base_matches_e30"] = bool((base_all == e30).all())
    print(f"seed {seed}: {len(target)} target, {len(control)} control; BASE reproduces E30 on all 200: "
          f"{res['base_matches_e30']}", flush=True)
    idx = np.r_[target, control]
    for name, (ti, s, el, cs) in VARIANTS.items():
        o = base_all[idx] if name == "BASE" else classify(play(agent, critic, tr_start[idx], tr_goal[idx], ti, s, el, cs), tr_goal[idx])
        res[name] = o.tolist()
        t = o[:len(target)]; c = o[len(target):]
        print(f"seed {seed} {name:8s}: target fixed {(t == 'SUCCESS').mean():.0%} | control kept {(c == 'SUCCESS').mean():.0%}", flush=True)
    json.dump(res, open(f"out/e40_seed{seed}.json", "w"))


def summary():
    R = [json.load(open(f"out/e40_seed{s}.json")) for s in range(5)]
    print("E40 SUMMARY: swap test on the newborn's near-goal failures (pooled over 5 seeds)")
    print(f"  BASE reproduces E30 on all 200 tasks: {[r['base_matches_e30'] for r in R]}")
    nT = sum(len(r["target"]) for r in R); nC = sum(len(r["control"]) for r in R)
    print(f"  {nT} target tasks (near miss / not settled), {nC} control tasks (successes)\n")
    print(f"  {'variant':9s}" + "".join(f"{k[:11]:>12s}" for k in OUTCOMES) + f"{'control kept':>14s}")
    fix = {}
    for v in VARIANTS:
        t = np.concatenate([np.array(r[v][:len(r['target'])]) for r in R])
        c = np.concatenate([np.array(r[v][len(r['target']):]) for r in R])
        fix[v] = (t == "SUCCESS").mean()
        print(f"  {v:9s}" + "".join(f"{(t == k).mean():12.1%}" for k in OUTCOMES) + f"{(c == 'SUCCESS').mean():14.1%}")
    ch = fix["RESEED"]
    print(f"\n  chance fix rate (RESEED) = {ch:.1%}")
    for v, rule in [("TRUE", "PREDICTOR IS A CAUSE"), ("BIG", "SEARCH IS A CAUSE")]:
        ok = fix[v] >= 0.5 and fix[v] >= ch + 0.25
        print(f"  {rule}: {v} fixes {fix[v]:.1%} (need >= 50% and >= {ch + 0.25:.1%}) -> {'YES' if ok else 'NO'}")
    print(f"  CRITIC IS THE MAIN CAUSE: TRUE+BIG fixes {fix['TRUE+BIG']:.1%} (need < 50%) -> "
          f"{'YES' if fix['TRUE+BIG'] < 0.5 else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
