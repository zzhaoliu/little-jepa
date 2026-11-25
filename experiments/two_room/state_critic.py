"""E44: critic or encoder? The 48k agent's failures left by true physics (E43) are mostly wall
goals. Remove the encoder entirely: the same TD rest-recipe critic, trained on the TRUE state
(x, y, vx, vy; goal = (x, y, 0, 0)), true physics imagining (OraclePredictor), CEM as E43.
Same walks (walks_with_rests on TR(seed)), same 20k steps, same planner, all 200 Two-Room tasks.
Variants: STATE (CEM seed 0), STATE-RESEED (CEM seed 1).
Rules (docs/experiments/, E44, set before running), pooled over 5 seeds:
  ENCODER IS A CAUSE       STATE fixes >= 50% of E43's 25 leftovers (failed under TRUE and
                           TRUE+BIG), averaged over the two CEM seeds
  CRITIC RECIPE IS A CAUSE STATE's failure rate on wall goals (0.045-0.07 from a wall) >= 10%
                           AND >= 3x its rate on open goals (> 0.1 from a wall); both CEM seeds averaged
Run one seed:  PYTHONPATH=. python experiments/two_room/state_critic.py SEED   (out/e44_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/two_room/state_critic.py summary"""
import os, sys, json, time, numpy as np, torch
torch.set_num_threads(1)
from jepa.data.random_walks import walks_with_rests
from jepa.planning.cem import CEM
from jepa.models.predictors import OraclePredictor
from jepa.planning.critics import train_td, critic_net
from experiments.two_room.two_room_r0 import TR, tr_start, tr_goal
from experiments.two_room.swap_near_miss import classify
from experiments.two_room.failure_analysis import OUTCOMES

CACHE = "out/cache/e44"
BINS = [(0, 0.045), (0.045, 0.07), (0.07, 0.1), (0.1, 1.0)]


def wall_dist(p, w=None):
    """Distance from a goal position to the nearest wall face or table edge (probe circles, 0.001 steps)."""
    w = w or TR(seed=0)
    ang = np.linspace(0, 2 * np.pi, 64, endpoint=False); ring = np.stack([np.cos(ang), np.sin(ang)], 1)
    for r in np.arange(0.001, 0.3, 0.001):
        P = p + r * ring
        if w.in_solid(P).any() or (P <= 0).any() or (P >= 1).any():
            return r
    return 0.3


def play(critic, cem_seed):
    C = lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1)
    planner = CEM(cost=C)
    model = OraclePredictor(TR(seed=0))
    w = TR(seed=0); low, high = torch.from_numpy(w.action_low), torch.from_numpy(w.action_high)
    torch.manual_seed(cem_seed)
    env = TR(); env.reset(len(tr_start), start=tr_start)
    goal = torch.from_numpy(np.hstack([tr_goal[:, :2], np.zeros((len(tr_goal), 2))]).astype(np.float32))
    with torch.no_grad():
        for _ in range(40):
            z = torch.from_numpy(env.true_state().astype(np.float32))
            push = planner(z, goal, model, low, high)
            env.respond(push.numpy())
    return env.true_state()


def one_seed(seed):
    t = time.time()
    world = TR(seed=seed)
    path = f"{CACHE}/seed{seed}_state_critic.pt"
    if os.path.exists(path):
        critic = critic_net(D=4); critic.load_state_dict(torch.load(path))
    else:
        walks = walks_with_rests(world, 3000)
        critic = train_td(world, None, OraclePredictor(TR(seed=seed)), walks, seed, verbose=True)
        os.makedirs(CACHE, exist_ok=True); torch.save(critic.state_dict(), path)
    res = {}
    for name, cs in [("STATE", 0), ("STATE-RESEED", 1)]:
        o = classify(play(critic, cs), tr_goal)
        res[name] = o.tolist()
        print(f"seed {seed} {name:12s}: success {(o == 'SUCCESS').mean():.1%} ({time.time() - t:.0f}s)", flush=True)
    json.dump(res, open(f"out/e44_seed{seed}.json", "w"))


def summary():
    R = [json.load(open(f"out/e44_seed{s}.json")) for s in range(5)]
    E = [json.load(open(f"out/e43_seed{s}.json")) for s in range(5)]
    d = np.array([wall_dist(p) for p in tr_goal[:, :2]])
    print("E44 SUMMARY: TD critic on the TRUE state + true physics (no encoder), 200 tasks x 5 seeds")
    print(f"  {'variant':13s}" + "".join(f"{k[:11]:>12s}" for k in OUTCOMES))
    for v in ["STATE", "STATE-RESEED"]:
        o = np.concatenate([np.array(r[v], dtype=object) for r in R])
        print(f"  {v:13s}" + "".join(f"{(o == k).mean():12.1%}" for k in OUTCOMES))
    print("  (48k agent, E42 S48: success 91.9%)")
    # 1. the 25 leftovers
    fixed, n = [], 0
    for r, e in zip(R, E):
        for i, t in enumerate(e["target"]):
            if e["TRUE"][i] != "SUCCESS" and e["TRUE+BIG"][i] != "SUCCESS":
                n += 1; fixed.append(np.mean([r[v][t] == "SUCCESS" for v in ["STATE", "STATE-RESEED"]]))
    fx = float(np.mean(fixed))
    print(f"\n  E43 leftovers: {n}; STATE fixes {fx:.1%} (mean of the two CEM seeds)")
    # 2. failure rate by the goal's distance from a wall
    base = np.zeros(200)
    for e in E:
        for t in e["target"]:
            base[t] += 1
    print(f"\n  failure rate by goal distance from the nearest wall (STATE: mean of both CEM seeds)")
    rate = {}
    for lo, hi in BINS:
        m = (d >= lo) & (d < hi)
        f = np.mean([[x != "SUCCESS" for x in np.array(r[v], dtype=object)[m]] for r in R for v in ["STATE", "STATE-RESEED"]])
        rate[(lo, hi)] = f
        print(f"    {lo:.3f}-{hi:.3f}: {m.sum():3d} goals | STATE {f:6.1%} | 48k agent {base[m].sum() / (5 * m.sum()):6.1%}")
    wall, open_ = rate[(0.045, 0.07)], rate[(0.1, 1.0)]
    print(f"\n  ENCODER IS A CAUSE: STATE fixes {fx:.1%} of the leftovers (need >= 50%) -> {'YES' if fx >= 0.5 else 'NO'}")
    ok = wall >= 0.10 and wall >= 3 * open_
    print(f"  CRITIC RECIPE IS A CAUSE: wall goals {wall:.1%} vs open {open_:.1%} (need >= 10% and >= 3x) -> {'YES' if ok else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
