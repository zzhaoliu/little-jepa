"""E33: is the "goal = after 3 zero pushes" recipe biasing the agent? Diagnosis, no training.

Agents: the 5 cached point-mass round-0 agents (TD critic on walks with rests), open table.
(a) Behaviour near the goal, two conditions:
    standard: the 200 eval tasks (start still), where the "still" failures were observed;
    moving:   200 run-up tasks (learner's request: test braking where it is needed). Start still
              0.40-0.50 from a goal in [0.3, 0.7]^2, then 2 full pushes straight at the goal
              (the run-up, not the agent's). The agent takes over arriving fast, with the run-up
              push as its remembered last push.
    Every push made while within 0.15 of the goal and moving (speed > 0.05) is classified:
    BRAKE (component against the velocity >= 0.3), COAST (push size < 0.2), OTHER.
    Oracle = the same CEM with true physics and the true-state cost, same tasks (seed-free).
(b) Values vs truth: dots AT the goal moving at speed ~0, 0.1, 0.2, 0.3 (64 each, random
    directions). Truth = fewest pushes to "within 0.05 and speed < 0.05" by brute force over a
    7x7 push grid, up to 3 pushes (4 = more; the grid makes truth an upper bound). Gap = critic -
    truth; the critic's constant offset cancels in gap(s) - gap(0).
Rules (docs/experiments/, E33, set before running), mean over 5 seeds, per condition:
  BEHAVIOUR BIAS  learned COAST share >= 2x the oracle's AND learned BRAKE share <= half the oracle's
  VALUE BIAS      gap(0.3) - gap(0) >= 1 push
Run:      PYTHONPATH=. python experiments/two_room/rest_bias.py SEED | oracle   (out/e33_*.json)
Summary:  PYTHONPATH=. python experiments/two_room/rest_bias.py summary"""
import sys, json, numpy as np, torch
torch.set_num_threads(1)
from jepa.worlds.point_mass import PointMassWorld
from jepa.planning.cem import CEM
from jepa.models.predictors import OraclePredictor
from jepa.evaluation.reaching import make_tasks

STEPS, NEAR, MOVING = 40, 0.15, 0.05
std_start, std_goal = make_tasks(200)                       # seed 123, as always


def moving_tasks(n=200, seed=321):
    rng = np.random.default_rng(seed)
    goal = np.zeros((0, 4), np.float32); start = np.zeros((0, 4), np.float32)
    while len(goal) < n:
        g = rng.uniform(0.3, 0.7, (4 * n, 2)); ang = rng.uniform(0, 2 * np.pi, 4 * n)
        dist = rng.uniform(0.40, 0.50, 4 * n)
        s = g - dist[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
        ok = ((s > 0.02) & (s < 0.98)).all(1)
        pad = np.zeros((ok.sum(), 2))
        goal = np.concatenate([goal, np.hstack([g[ok], pad])]).astype(np.float32)
        start = np.concatenate([start, np.hstack([s[ok], pad])]).astype(np.float32)
    return start[:n], goal[:n]


mv_start, mv_goal = moving_tasks()
TASKS = {"standard": (std_start, std_goal, False), "moving": (mv_start, mv_goal, True)}


def episodes(start, goal, runup, learned=None):
    """learned = (agent, critic) or None for the oracle. -> states (n, 41, 4), pushes (n, 40, 2)."""
    env = PointMassWorld()
    frames = env.reset(len(start), start=start)
    push0 = np.zeros((len(start), 2), np.float32)
    if runup:                                                 # 2 full pushes straight at the goal
        d = goal[:, :2] - start[:, :2]
        push0 = (d / np.abs(d).max(1, keepdims=True)).astype(np.float32)
        for _ in range(2):
            frames = env.respond(push0)
    torch.manual_seed(0)
    if learned is not None:
        agent, critic = learned
        planner = CEM(cost=lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1))
        agent.reset(len(start)); agent.receive_goal(env.render(goal))
        agent.last_push = torch.from_numpy(push0)
    else:
        planner, oracle_goal = CEM(), torch.from_numpy(goal)
    S, P = [env.true_state()], []
    with torch.no_grad():
        for _ in range(STEPS):
            if learned is not None:
                agent.observe(frames)
                push = planner(agent._z_now, agent._z_goal, agent.predictor, agent.low, agent.high)
                agent.last_push = push
            else:
                push = planner(torch.from_numpy(env.true_state()), oracle_goal, OraclePredictor(env),
                               torch.from_numpy(env.action_low), torch.from_numpy(env.action_high))
            frames = env.respond(push.numpy())
            P.append(push.numpy()); S.append(env.true_state())
    return np.stack(S, 1), np.stack(P, 1)


def behaviour(S, P, goal):
    """Push classes near the goal while moving, approach speed, reached, still."""
    s, a = S[:, :-1], P                                        # state BEFORE each push
    d = np.linalg.norm(s[:, :, :2] - goal[:, None, :2], axis=2)
    v = s[:, :, 2:]; speed = np.linalg.norm(v, axis=2)
    sel = (d < NEAR) & (speed > MOVING)
    against = -(a * v).sum(2) / np.maximum(speed, 1e-9)
    size = np.linalg.norm(a, axis=2)
    brake, coast = sel & (against >= 0.3), sel & (size < 0.2)
    first = np.argmax(d < NEAR, axis=1); got = (d < NEAR).any(1)
    approach = speed[np.arange(len(s)), first][got]
    f = S[:, -1]; dist = np.linalg.norm(f[:, :2] - goal[:, :2], axis=1); hit = dist < 0.05
    return dict(n_pushes=int(sel.sum()), brake=float(brake.sum() / max(sel.sum(), 1)),
                coast=float(coast.sum() / max(sel.sum(), 1)),
                other=float((sel & ~brake & ~coast).sum() / max(sel.sum(), 1)),
                approach_speed=float(approach.mean()), reached=float(hit.mean()),
                still=float((hit & (np.linalg.norm(f[:, 2:], axis=1) < 0.05)).mean()))


# ---------- (b) values vs truth ----------
BINS = [0.0, 0.1, 0.2, 0.3]


def value_states(per_bin=64, seed=999, world_cls=PointMassWorld):
    """Records (s0 --push--> s1) with s1 in the middle of the table and speed in a bin.
    Goal = s1's position, still. -> s0, push, s1, bin index.
    world_cls with an inner wall (E34): s1 also kept 0.2 or more from the wall's centre line."""
    w = world_cls(seed=seed)
    out = {b: [] for b in range(len(BINS))}
    while min(len(v) for v in out.values()) < per_bin:
        s0 = w.sample_states(20000); p = w.sample_actions(20000); s1 = s0.copy()
        for _ in range(w.ticks_per_act):
            s1 = w.step(s1, p)
        mid = ((s1[:, :2] > 0.15) & (s1[:, :2] < 0.85)).all(1)
        if hasattr(w, "in_solid"):
            mid &= np.abs(s1[:, 0] - w.WALL_X) >= 0.2
        sp = np.linalg.norm(s1[:, 2:], axis=1)
        for b, c in enumerate(BINS):
            m = mid & ((sp < 0.025) if c == 0 else (np.abs(sp - c) < 0.025))
            for i in np.where(m)[0][:per_bin - len(out[b])]:
                out[b].append((s0[i], p[i], s1[i]))
    rows = [(b, *r) for b in out for r in out[b][:per_bin]]
    b, s0, p, s1 = (np.array(x) for x in zip(*rows))
    return s0.astype(np.float32), p.astype(np.float32), s1.astype(np.float32), b


def truth_pushes(s1, max_depth=3, world_cls=PointMassWorld, grid_n=7):
    """Fewest pushes (grid_n x grid_n grid) from s1 to within 0.05 of s1's position with speed < 0.05."""
    w = world_cls(seed=0)
    g = np.linspace(-1, 1, grid_n); grid = np.array([[x, y] for x in g for y in g], np.float32)   # (49, 2)
    out = np.full(len(s1), max_depth + 1)
    for k, s in enumerate(s1):
        target = s[:2]
        ok = lambda st: (np.linalg.norm(st[:, :2] - target, axis=1) < 0.05) & (np.linalg.norm(st[:, 2:], axis=1) < 0.05)
        frontier = s[None]
        if ok(frontier).any():
            out[k] = 0; continue
        for depth in range(1, max_depth + 1):
            st = np.repeat(frontier, len(grid), 0); a = np.tile(grid, (len(frontier), 1))
            for _ in range(w.ticks_per_act):
                st = w.step(st, a)
            if ok(st).any():
                out[k] = depth; break
            frontier = st
    return out


def values(seed):
    from experiments.point_mass.td_critic import round0
    _, agent, critic, _ = round0(seed)
    s0, p, s1, b = value_states()
    w = PointMassWorld(seed=0)
    goal = np.hstack([s1[:, :2], np.zeros_like(s1[:, :2])]).astype(np.float32)
    with torch.no_grad():
        z = agent.encoder(torch.from_numpy(np.stack([w.render(s0), w.render(s1)], 1)), torch.from_numpy(p))
        gf = torch.from_numpy(w.render(goal))
        zg = agent.encoder(torch.stack([gf, gf], 1), torch.zeros(len(goal), 2))
        V = critic(torch.cat([z, zg], 1)).squeeze(1).numpy()
    return V, b


def one(which):
    res = {}
    if which == "oracle":
        for name, (st, gl, ru) in TASKS.items():
            res[name] = behaviour(*episodes(st, gl, ru), gl)
            print(f"oracle {name}: {res[name]}", flush=True)
        s0, p, s1, b = value_states()
        T = truth_pushes(s1)
        res["truth"] = {f"{c}": T[b == i].tolist() for i, c in enumerate(BINS)}
        print("truth fewest pushes per speed bin (mean):", {c: float(T[b == i].mean()) for i, c in enumerate(BINS)}, flush=True)
    else:
        from experiments.point_mass.td_critic import round0
        seed = int(which)
        _, agent, critic, _ = round0(seed)
        for name, (st, gl, ru) in TASKS.items():
            res[name] = behaviour(*episodes(st, gl, ru, (agent, critic)), gl)
            print(f"seed {seed} {name}: {res[name]}", flush=True)
        V, b = values(seed)
        res["V"] = {f"{c}": V[b == i].tolist() for i, c in enumerate(BINS)}
    json.dump(res, open(f"out/e33_{which}.json", "w"))


def summary():
    O = json.load(open("out/e33_oracle.json")); R = [json.load(open(f"out/e33_{s}.json")) for s in range(5)]
    print("E33 SUMMARY. (a) pushes near the goal (< 0.15) while moving (speed > 0.05); mean over 5 seeds")
    for cond in TASKS:
        print(f"\n  {cond} tasks:{'':4s}{'BRAKE':>8s}{'COAST':>8s}{'OTHER':>8s}{'approach speed':>16s}{'reached':>9s}{'still':>8s}{'pushes':>8s}")
        L = {k: np.mean([r[cond][k] for r in R]) for k in R[0][cond]}
        for who, x in [("learned", L), ("oracle", O[cond])]:
            print(f"  {who:20s}{x['brake'] * 100:8.1f}{x['coast'] * 100:8.1f}{x['other'] * 100:8.1f}"
                  f"{x['approach_speed']:16.3f}{x['reached'] * 100:9.1f}{x['still'] * 100:8.1f}{x['n_pushes']:8.0f}")
        print(f"  learned per seed BRAKE / COAST: " + " | ".join(f"{r[cond]['brake'] * 100:.0f} / {r[cond]['coast'] * 100:.0f}" for r in R))
        bias = L["coast"] >= 2 * O[cond]["coast"] and L["brake"] <= 0.5 * O[cond]["brake"]
        print(f"  BEHAVIOUR BIAS ({cond}): coast {L['coast'] * 100:.1f} vs 2x oracle {2 * O[cond]['coast'] * 100:.1f}; "
              f"brake {L['brake'] * 100:.1f} vs half oracle {0.5 * O[cond]['brake'] * 100:.1f} -> {'YES' if bias else 'NO'}")
    print("\n(b) critic vs true fewest pushes, dots AT the goal moving at speed s (64 states per speed)")
    print(f"  {'speed':>6s}{'truth':>8s}{'critic':>8s}{'gap':>8s}   gap per seed")
    gaps = {}
    for c in BINS:
        t = np.mean(O["truth"][f"{c}"])
        per = [np.mean(np.array(r["V"][f"{c}"]) - np.array(O["truth"][f"{c}"])) for r in R]
        gaps[c] = np.mean(per)
        print(f"  {c:6.1f}{t:8.2f}{np.mean([np.mean(r['V'][f'{c}']) for r in R]):8.2f}{gaps[c]:8.2f}   "
              + " / ".join(f"{g:.2f}" for g in per))
    extra = gaps[0.3] - gaps[0.0]
    print(f"  VALUE BIAS: gap(0.3) - gap(0) = {extra:+.2f} pushes (need >= +1) -> {'YES' if extra >= 1 else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one(sys.argv[1])
