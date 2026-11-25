"""E29: the TD critic also learns from my own episodes (E27's test, now with the step rule), 5 seeds.

Round 0 = E28's agent (random data, TD critic). Both branches start from it; the world model
learns from own episodes in both (E26 loop: practice tasks seed 1000 + r, retrained from scratch).
  A: TD critic retrained each round on the exploration walks only.
  B: TD critic retrained each round on the walks + ALL own practice episodes so far (40 planned
     pushes + 3 rests; the moment after the rests is a still goal moment; half of each batch).
E27 (hindsight labels) collapsed B: a dot loitering at the goal got "19 pushes to go". With the
step rule, "stay" is always a candidate, so a loitering state's target is ~1 + V(goal).
Diagnostic: critic value on own-episode moments already within 0.05 of the end spot.
Rules (set before running), at round 3, B vs A:
  NO COLLAPSE if B's mean reached >= A's - 2 and no B seed < 80%.
  HELPS if B's wall-goal pins are >= 2 points lower on average AND lower in >= 4 of 5 seeds.
Run one seed:  PYTHONPATH=. python experiments/point_mass/td_self.py SEED   (writes out/e29_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/point_mass/td_self.py summary"""
import sys, json, time, numpy as np, torch
torch.set_num_threads(1)                                   # 5 seeds run as parallel processes
from jepa.data.random_walks import batches
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.evaluation.reaching import make_tasks, score
from experiments.point_mass.critic_hindsight import build, encode_source
from experiments.point_mass.td_critic import train_critic_td
from experiments.point_mass.self_data import run, eval_start, eval_goal, wall_goal

ROUNDS, REST = 3, 3


def evaluate(agent, critic, world):
    o = run(agent, critic, eval_start, eval_goal, world, measure=True)
    s = score(o["final"], eval_start, eval_goal)
    f = o["final"]; d = np.linalg.norm(f[:, :2] - eval_goal[:, :2], axis=1)
    pinned = ((f[:, :2] <= 0) | (f[:, :2] >= 1)).any(1) & (d >= 0.05)
    return {"reached": s["all"][0], "still": s["reached AND still (of all)"][0],
            "wall_goal": s["wall goal"][0], "centre_goal": s["centre goal"][0],
            "wall_pins": float(pinned[wall_goal].mean()), "flat_wall": float(o["flat"][o["wall"]].mean()),
            "flat_open": float(o["flat"][~o["wall"]].mean())}


def loiter_value(world, agent, critic, episodes):
    """Mean critic value on own-episode moments already within 0.05 of where the episode ends."""
    st, ac = episodes
    z, zg, gw, gt = encode_source(world, agent.encoder, st, ac)
    n, T = ac.shape[:2]
    near = np.linalg.norm(st[:, 1:, :2] - st[:, -1:, :2], axis=2) < 0.05          # (n, T) moments 1..T
    with torch.no_grad():
        v = critic(torch.cat([z.reshape(-1, 16), zg[:, -1:].expand(-1, T, -1).reshape(-1, 16)], 1)).reshape(n, T).numpy()
    return float(v[near].mean()), float(near.mean())


def one_seed(seed):
    t = time.time(); keep = {}; res = {}
    world, agent0, _ = build(seed, verbose=False, keep=keep)
    critic0 = train_critic_td(world, agent0.encoder, agent0.predictor, keep["walks"], seed, verbose=False)
    res["round 0"] = evaluate(agent0, critic0, world)
    print(f"seed {seed} round 0: {res['round 0']}", flush=True)
    br = {b: dict(agent=agent0, critic=critic0, f=keep["frames"], p=keep["pushes"], eps=None) for b in "AB"}
    for r in range(1, ROUNDS + 1):
        tr_start, tr_goal = make_tasks(200, seed=1000 + r)
        for b, x in br.items():
            o = run(x["agent"], x["critic"], tr_start, tr_goal, world, record=True, rest=REST)
            x["f"] = np.concatenate([x["f"], o["frames"]]); x["p"] = np.concatenate([x["p"], o["pushes"]])
            e = o["episode"]
            x["eps"] = e if x["eps"] is None else tuple(np.concatenate([u, v]) for u, v in zip(x["eps"], e))
            torch.manual_seed(seed)
            ag = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
            ag.train(batches(x["f"], x["p"], batch_size=256), steps=3000, verbose=False)
            x["agent"] = ag
            x["critic"] = train_critic_td(world, ag.encoder, ag.predictor, keep["walks"], seed, verbose=False,
                                          extra=x["eps"] if b == "B" else None)
            res[f"{b} r{r}"] = evaluate(ag, x["critic"], world)
            res[f"{b} r{r}"]["loiter_value"], res[f"{b} r{r}"]["loiter_frac"] = loiter_value(world, ag, x["critic"], e)
            print(f"seed {seed} {b} r{r}: {res[f'{b} r{r}']}", flush=True)
    json.dump(res, open(f"out/e29_seed{seed}.json", "w"))
    print(f"seed {seed} done ({time.time() - t:.0f}s)", flush=True)


def summary():
    R = [json.load(open(f"out/e29_seed{s}.json")) for s in range(5)]
    print("E29 SUMMARY (mean over 5 seeds; wall-goal pins % of 70 wall goals; loiter = critic value on")
    print("own-episode moments already within 0.05 of the end spot, pushes)")
    print(f"  {'branch':8s} {'reached':>8s} {'still':>7s} {'wall g':>7s} {'pins':>6s} {'per-seed pins':>30s} {'flat wall':>10s} {'loiter':>7s}")
    for tag in R[0]:
        g = lambda k: np.array([r[tag][k] for r in R]) * (100 if k in ("reached", "still", "wall_goal", "wall_pins") else 1)
        lv = f"{g('loiter_value').mean():7.2f}" if "loiter_value" in R[0][tag] else "      -"
        print(f"  {tag:8s} {g('reached').mean():7.1f}% {g('still').mean():6.1f}% {g('wall_goal').mean():6.1f}% "
              f"{g('wall_pins').mean():5.1f}% {' / '.join(f'{v:4.1f}' for v in g('wall_pins')):>30s} "
              f"{g('flat_wall').mean():+10.2f} {lv}")
    a = lambda k: np.array([r["A r3"][k] for r in R]) * 100
    b = lambda k: np.array([r["B r3"][k] for r in R]) * 100
    nc = b("reached").mean() >= a("reached").mean() - 2 and b("reached").min() >= 80
    helps = (a("wall_pins") - b("wall_pins")).mean() >= 2 and (b("wall_pins") < a("wall_pins")).sum() >= 4
    print(f"\nNO COLLAPSE: B reached {b('reached').mean():.1f} vs A {a('reached').mean():.1f}, lowest B seed "
          f"{b('reached').min():.1f} -> {'PASS' if nc else 'FAIL'}")
    print(f"HELPS: pins A - B = {(a('wall_pins') - b('wall_pins')).mean():+.1f} points, B lower in "
          f"{(b('wall_pins') < a('wall_pins')).sum()} of 5 -> {'YES' if helps else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
