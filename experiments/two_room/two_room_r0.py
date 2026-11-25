"""E30: Two-Room, round 0. Newborn (N) vs fine-tuned from the point mass (F), 10% and 100% data.

ONE change between N and F: the starting weights of encoder, predictor and TD critic
(random vs the point-mass round-0 agent of the same seed, `round0(seed)`). Same Two-Room data,
same steps (JEPA 3000, TD 20000), same tasks.
Looks (no rule): Z = the point-mass agent on Two-Room untouched; forgetting = F100 on the old
open-table tasks; failure detectors (a) surprise, (b) TD shortfall, (c) final critic value.
Rules (docs/experiments/, E30, set before running):
  TRANSFER HELPS  at 10%: F - N >= 5 points reached AND F > N in >= 4 of 5 seeds
  TRANSFER HURTS  at 100%: F < N by >= 2 points
  CROSS-ROOM IS THE PROBLEM  N100: detour split >= 10 points below same room
  DETECTOR USABLE  AUROC >= 0.8 on >= 4 of 5 seeds (N100; n/a for a seed with < 5 failures)
Detector (b), defined before running: shortfall at push t = (1 + V_{t+1}) - V_t, i.e. how much
LESS than the promised 1 push of progress was made; mean over pushes where V_t >= 2 (outside the
goal pit, where the shortfall is ~1 by construction even after success).
Run one seed:  PYTHONPATH=. python experiments/two_room/two_room_r0.py SEED   (writes out/e30_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/two_room/two_room_r0.py summary"""
import sys, json, time, numpy as np, torch
torch.set_num_threads(1)                                   # 5 seeds run as parallel processes
from jepa.worlds.point_mass import PointMassWorld
from jepa.worlds.two_room import TwoRoomWorld
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.evaluation.reaching import make_tasks
from jepa.planning.critics import train_td
from experiments.point_mass.td_critic import round0

STEPS, REACHED, STILL = 40, 0.05, 0.05
SIZES = {"10": (3000, 300), "100": (30000, 3000)}           # (world-model records, critic walks)
TR = TwoRoomWorld
pm_start, pm_goal = make_tasks(200)                         # the old open-table tasks (seed 123)
tr_start, tr_goal = make_tasks(200, world_cls=TR)           # the Two-Room tasks (seed 123)


# ---------- task splits (geometry only, from the true positions) ----------
def _clear(w, a, b):
    t = np.linspace(0, 1, 201)[:, None]
    return not w.in_solid(a + t * (b - a)).any()


def path_length(a, b):
    """Shortest way from a to b around the inner wall: straight, or via the door's corners."""
    w = TR(seed=0)
    if _clear(w, a, b):
        return float(np.linalg.norm(b - a))
    xs, ys = (TR.WALL_X - TR.HALF, TR.WALL_X + TR.HALF), (TR.DOOR_LO, TR.DOOR_HI)
    corners = [np.array([x, y]) for x in xs for y in ys]
    best = np.inf
    for c in corners:
        for c2 in corners:
            if _clear(w, a, c) and _clear(w, c, c2) and _clear(w, c2, b):
                best = min(best, np.linalg.norm(c - a) + np.linalg.norm(c2 - c) + np.linalg.norm(b - c2))
    return float(best)


A, B = tr_start[:, :2], tr_goal[:, :2]
PATH = np.array([path_length(a, b) for a, b in zip(A, B)])
OTHER = (A[:, 0] < 0.5) != (B[:, 0] < 0.5)
DETOUR = PATH > np.linalg.norm(B - A, axis=1) + 1e-6
SPLITS = {"same room": ~OTHER, "door straight": OTHER & ~DETOUR, "detour": OTHER & DETOUR}
BINS = {"path 0-0.3": PATH < 0.3, "path 0.3-0.6": (PATH >= 0.3) & (PATH < 0.6),
        "path 0.6-0.9": (PATH >= 0.6) & (PATH < 0.9), "path 0.9+": PATH >= 0.9}


# ---------- one batch of episodes, recording what a real robot could compute ----------
def episodes(agent, critic, start, goal, world_cls):
    """Same episode as self_data.run (40 pushes, no self-stop, CEM samples seeded 0). Extra,
    without touching any randomness: z_pred = predictor(z_t, push_t) vs the z seen after it,
    and the critic's value V_t at every push. -> dict of per-task numpy arrays."""
    C = lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1)
    planner = CEM(cost=C)
    torch.manual_seed(0)
    env = world_cls()
    frames = env.reset(len(start), start=start)
    agent.reset(len(start)); agent.receive_goal(env.render(goal))
    surprise, V = [], []
    with torch.no_grad():
        agent.observe(frames)
        for _ in range(STEPS):
            z = agent._z_now
            V.append(C(z, agent._z_goal).numpy())
            push = planner(z, agent._z_goal, agent.predictor, agent.low, agent.high)
            z_pred = agent.predictor(z, push)
            agent.last_push = push
            frames = env.respond(push.numpy())
            agent.observe(frames)
            surprise.append((z_pred - agent._z_now).norm(dim=1).numpy())
        V.append(C(agent._z_now, agent._z_goal).numpy())
    f = env.true_state(); V = np.stack(V)                         # V: (41, n)
    d = np.linalg.norm(f[:, :2] - goal[:, :2], axis=1)
    hit = d < REACHED
    short = (1 + V[1:]) - V[:-1]                                   # (40, n)
    away = V[:-1] >= 2
    shortfall = np.where(away.any(0), (short * away).sum(0) / np.maximum(away.sum(0), 1), 0.0)
    near_inner = np.zeros(len(f), bool)                            # touching the inner wall (Two-Room only)
    if world_cls is TR:
        w = TR(seed=0)
        for dx, dy in [(0.005, 0), (-0.005, 0), (0, 0.005), (0, -0.005)]:
            near_inner |= w.in_solid(f[:, :2] + np.array([dx, dy]))
    return dict(reached=hit, still=hit & (np.linalg.norm(f[:, 2:], axis=1) < STILL),
                outer_pin=((f[:, :2] <= 0) | (f[:, :2] >= 1)).any(1) & ~hit,
                inner_pin=near_inner & ~hit, dist=d,
                surprise=np.stack(surprise).mean(0), shortfall=shortfall, v_final=V[-1])


def auroc(signal, failed):
    """P(a random failed episode scores higher than a random successful one); ties count half.
    None if fewer than 5 failures or 5 successes (too few to mean anything)."""
    pos, neg = signal[failed], signal[~failed]
    if len(pos) < 5 or len(neg) < 5:
        return None
    gt = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    return float(gt)


def summarize(o, two_room=True):
    r = {k: float(o[k].mean()) for k in ["reached", "still", "outer_pin", "inner_pin"]}
    if two_room:
        for name, m in {**SPLITS, **BINS}.items():
            r[name] = float(o["reached"][m].mean())
    failed = ~o["reached"]
    r["failures"] = int(failed.sum())
    for k in ["surprise", "shortfall", "v_final"]:
        r[f"auroc {k}"] = auroc(o[k], failed)
    r["_per_task"] = {k: v.astype(float).tolist() for k, v in o.items()}   # kept for later looks
    return r


# ---------- one seed ----------
def one_seed(seed):
    t0 = time.time(); res = {}
    pm_world, pm_agent, pm_critic, _ = round0(seed)              # cached after the first call
    res["point mass (old tasks)"] = summarize(episodes(pm_agent, pm_critic, pm_start, pm_goal, PointMassWorld), False)
    print(f"seed {seed} point-mass agent on old tasks: {res['point mass (old tasks)']['reached']:.1%} "
          f"(E28 TD per seed: 97.5 / 95.0 / 99.0 / 99.0 / 97.0)", flush=True)
    res["Z"] = summarize(episodes(pm_agent, pm_critic, tr_start, tr_goal, TR))
    print(f"seed {seed} Z (zero-shot): {res['Z']['reached']:.1%}", flush=True)
    for size, (n_rec, n_walks) in SIZES.items():
        for init in "NF":
            t = time.time()
            torch.manual_seed(seed)
            world = TR(seed=seed)                                  # same seed -> same data for N and F
            frames, pushes, _ = data_maker(world, n_rec)
            agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high,
                          arrive_dist=0.0)
            if init == "F":
                agent.encoder.load_state_dict(pm_agent.encoder.state_dict())
                agent.predictor.load_state_dict(pm_agent.predictor.state_dict())
            agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
            walks = walks_with_rests(world, n_walks)
            critic = train_td(world, agent.encoder, agent.predictor, walks, seed, verbose=False,
                              init=pm_critic if init == "F" else None)
            name = f"{init}{size}"
            res[name] = summarize(episodes(agent, critic, tr_start, tr_goal, TR))
            r = res[name]
            print(f"seed {seed} {name}: reached {r['reached']:.1%} | same {r['same room']:.1%} "
                  f"door {r['door straight']:.1%} detour {r['detour']:.1%} | inner pins {r['inner_pin']:.1%} "
                  f"| AUROC a/b/c {r['auroc surprise']} / {r['auroc shortfall']} / {r['auroc v_final']} "
                  f"({time.time() - t:.0f}s)", flush=True)
            if name == "F100":
                res["F100 forgetting (old tasks)"] = summarize(
                    episodes(agent, critic, pm_start, pm_goal, PointMassWorld), False)
                print(f"seed {seed} F100 on old tasks: {res['F100 forgetting (old tasks)']['reached']:.1%}", flush=True)
    json.dump(res, open(f"out/e30_seed{seed}.json", "w"))
    print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)


def summary():
    R = [json.load(open(f"out/e30_seed{s}.json")) for s in range(5)]
    m = lambda k, f: np.mean([r[k][f] for r in R]) * 100
    ps = lambda k, f: " / ".join(f"{r[k][f] * 100:.1f}" for r in R)
    cols = ["reached", "still", "same room", "door straight", "detour", "path 0-0.3", "path 0.3-0.6",
            "path 0.6-0.9", "path 0.9+", "inner_pin", "outer_pin"]
    print("E30 SUMMARY (mean over 5 seeds, %; Two-Room tasks: same room 102, door straight 21, detour 77)")
    print(f"{'':6s}" + "".join(f"{c[:13]:>14s}" for c in cols))
    for k in ["Z", "N10", "F10", "N100", "F100"]:
        print(f"{k:6s}" + "".join(f"{m(k, c):14.1f}" for c in cols))
    print("\nper seed reached:")
    for k in ["Z", "N10", "F10", "N100", "F100"]:
        print(f"  {k:5s} {ps(k, 'reached')}")
    print(f"\nold open-table tasks: point-mass agent {m('point mass (old tasks)', 'reached'):.1f}% "
          f"({ps('point mass (old tasks)', 'reached')}), F100 after Two-Room {m('F100 forgetting (old tasks)', 'reached'):.1f}% "
          f"({ps('F100 forgetting (old tasks)', 'reached')})")
    print("\nfailure detectors, AUROC per seed (failures in brackets):")
    for k in ["N100", "F100", "N10", "F10"]:
        for d in ["surprise", "shortfall", "v_final"]:
            vals = [r[k][f"auroc {d}"] for r in R]
            print(f"  {k:5s} {d:10s} " + " / ".join("n/a" if v is None else f"{v:.2f}" for v in vals)
                  + f"   ({' / '.join(str(r[k]['failures']) for r in R)})")
    a = np.array([[r[k]["reached"] for r in R] for k in ["N10", "F10", "N100", "F100"]]) * 100
    gain10, won = a[1].mean() - a[0].mean(), int((a[1] > a[0]).sum())
    print(f"\nTRANSFER HELPS (10%): F - N = {gain10:+.1f} points (need >= +5), F > N in {won}/5 seeds (need >= 4) "
          f"-> {'YES' if gain10 >= 5 and won >= 4 else 'NO'}")
    d100 = a[3].mean() - a[2].mean()
    print(f"TRANSFER HURTS (100%): F - N = {d100:+.1f} points (hurts if <= -2) -> {'YES' if d100 <= -2 else 'NO'}")
    gap = m("N100", "same room") - m("N100", "detour")
    print(f"CROSS-ROOM IS THE PROBLEM: N100 same room - detour = {gap:+.1f} points (need >= 10) -> {'YES' if gap >= 10 else 'NO'}")
    for d in ["surprise", "shortfall", "v_final"]:
        vals = [r["N100"][f"auroc {d}"] for r in R]
        ok = sum(v is not None and v >= 0.8 for v in vals)
        print(f"DETECTOR USABLE ({d}): AUROC >= 0.8 in {ok}/5 seeds (need >= 4; n/a = < 5 failures) -> {'YES' if ok >= 4 else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
