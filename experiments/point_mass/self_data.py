"""E26: learn from my own episodes (on-policy data aggregation), 32x32, 5 seeds.

Mechanism so far (E21, E25): the world model was trained on RANDOM walks only; the planner
drives into states random walks rarely visit (pressing into a wall with sustained pushes) and
exploits the model's errors there. Fix tried here: add the planner's OWN episodes to the
world model's training data, retrain, repeat.

Per seed:
  round 0 = the E13 agent (30k random records).
  round r = 1..3:
    SELF arm:    run the round r-1 SELF agent on 200 TRAINING tasks (seed 1000 + r, never the
                 eval tasks), cut its 40-push episodes into records (3 frames / 2 pushes, like
                 data_maker), add them to the pool, retrain JEPA FROM SCRATCH (same seed, same
                 3000 steps), retrain the critic on the new map (same exploration walks).
    CONTROL arm: same pool size, but the extra records are RANDOM (data_maker). Separates "my
                 own states" from "more records".
  Both arms scored on the usual 200 eval tasks, same CEM randomness (paired).
Mechanism check, both arms, every eval step: FLATTERY of the plan CEM chose = (critic summed
over the 10 steps that would REALLY happen) - (critic summed over the 10 imagined steps),
divided by 10, in pushes per step. Real = TrueImagination (physics, rendered, same encoder).
Split by whether the dot is touching a wall now. E21: the chosen plan at pinned states was
flattered by ~1 push per step.

Drop rule (set before running): KEEP the self-data loop only if at round 3, compared with the
control (same seed), wall-goal pins drop by >= 3 points on average AND are lower in >= 4 of 5
seeds. Otherwise drop it and close the pin question.
Run: PYTHONPATH=. python experiments/point_mass/self_data.py"""
import time, numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.data.random_walks import data_maker, batches
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.evaluation.reaching import make_tasks, score, report, NEAR_WALL
from experiments.point_mass.critic_hindsight import build, train_critic
from experiments.point_mass.swap_imagination import TrueImagination

ROUNDS, STEPS = 3, 40
eval_start, eval_goal = make_tasks(200)                    # seed 123, as always
wall_goal = (np.minimum(eval_goal[:, :2], 1 - eval_goal[:, :2]) < NEAR_WALL).any(1)


def run(agent, critic, start, goal, world, record=False, measure=False, rest=0):
    """40-push episodes, no self-stop. -> final states; records (frames, pushes) if record;
    flattery (steps, n), on-wall flags, distance and speed to/at the goal (steps, n) if measure.
    rest > 0 (E27): after the 40 pushes, `rest` zero pushes; the episode's true states and
    pushes incl. the rests are returned as out["episode"] (a hindsight source for the critic).
    The world-model records always come from the 40 planned pushes only."""
    C = lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1)
    planner = CEM(cost=C)
    true_im = TrueImagination(world, agent.encoder)
    torch.manual_seed(0)                                   # same CEM samples for both arms
    env = type(world)()                                    # same kind of world as the agent's (E30)
    frames = env.reset(len(start), start=start)
    agent.reset(len(start)); agent.receive_goal(env.render(goal))
    seq_f, seq_p, flat, wall = [frames[:, 1]], [], [], []
    seq_s, dist, speed = [env.true_state()], [], []
    for _ in range(STEPS):
        agent.observe(frames)
        with torch.no_grad():
            push = planner(agent._z_now, agent._z_goal, agent.predictor, agent.low, agent.high)
            if measure:                                    # no torch randomness: episode unchanged
                s = env.true_state()
                zi, zr = agent._z_now, torch.cat([torch.from_numpy(s), agent._z_now], 1)
                im = re = 0
                for h in range(planner.horizon):
                    a = planner.last_plan[:, h]
                    zi, zr = agent.predictor(zi, a), true_im(zr, a)
                    im, re = im + C(zi, agent._z_goal), re + C(zr[:, 4:], agent._z_goal)
                flat.append(((re - im) / planner.horizon).numpy())
                wall.append(((s[:, :2] <= 0) | (s[:, :2] >= 1)).any(1))
        agent.last_push = push
        frames = env.respond(push.numpy())
        seq_f.append(frames[:, 1]); seq_p.append(push.numpy())
        s1 = env.true_state(); seq_s.append(s1)
        dist.append(np.linalg.norm(s1[:, :2] - goal[:, :2], axis=1)); speed.append(np.linalg.norm(s1[:, 2:], axis=1))
    out = {"final": env.true_state()}
    if rest:                                               # stop pushing: friction makes it still
        acts = seq_p + [np.zeros_like(seq_p[0])] * rest
        for _ in range(rest):
            env.respond(np.zeros_like(seq_p[0])); seq_s.append(env.true_state())
        out["episode"] = (np.stack(seq_s, 1), np.stack(acts, 1))
    if record:                                             # records [f_k, f_k+1, f_k+2], [p_k+1, p_k+2]
        F, P = np.stack(seq_f, 1), np.stack(seq_p, 1)      # (n, 41, res, res), (n, 40, 2)
        out["frames"] = np.concatenate([F[:, k:k + 3] for k in range(STEPS - 1)])
        out["pushes"] = np.concatenate([P[:, k:k + 2] for k in range(STEPS - 1)])
    if measure:
        out["flat"], out["wall"] = np.stack(flat), np.stack(wall)
        out["dist"], out["speed"] = np.stack(dist), np.stack(speed)
    return out


def retrain(seed, world, frames, pushes, walks):
    """JEPA from scratch on (frames, pushes), then the critic on its map. -> agent, critic."""
    torch.manual_seed(seed)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high,
                  arrive_dist=0.0)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    return agent, train_critic(world, agent.encoder, walks, seed, verbose=False)


def evaluate(agent, critic, world, tag, seed, rows):
    o = run(agent, critic, eval_start, eval_goal, world, measure=True)
    s = score(o["final"], eval_start, eval_goal)
    d = np.linalg.norm(o["final"][:, :2] - eval_goal[:, :2], axis=1)
    pinned = ((o["final"][:, :2] <= 0) | (o["final"][:, :2] >= 1)).any(1) & (d >= 0.05)
    s["_wall_pins"] = pinned[wall_goal].mean()
    s["_flat_wall"], s["_flat_open"] = o["flat"][o["wall"]].mean(), o["flat"][~o["wall"]].mean()
    rows.setdefault(tag, []).append(s)
    print(f"  seed {seed} {tag:10s} reached {s['all'][0]:5.1%}  wall-goal pins {s['_wall_pins']:5.1%}  "
          f"flattery on wall {s['_flat_wall']:+.2f} / open {s['_flat_open']:+.2f} push/step", flush=True)


if __name__ == "__main__":
    rows = {}
    for seed in [0, 1, 2, 3, 4]:
        t = time.time()
        keep = {}
        world, agent, critic = build(seed, verbose=False, keep=keep)
        evaluate(agent, critic, world, "round 0", seed, rows)
        pool_f, pool_p = keep["frames"], keep["pushes"]               # SELF pool
        ctrl_f, ctrl_p = keep["frames"], keep["pushes"]               # CONTROL pool
        self_agent, self_critic = agent, critic
        for r in range(1, ROUNDS + 1):
            tr_start, tr_goal = make_tasks(200, seed=1000 + r)        # training tasks, not eval
            o = run(self_agent, self_critic, tr_start, tr_goal, world, record=True)
            pool_f = np.concatenate([pool_f, o["frames"]]); pool_p = np.concatenate([pool_p, o["pushes"]])
            f, p, _ = data_maker(PointMassWorld(seed=100 * seed + r), len(o["frames"]))
            ctrl_f = np.concatenate([ctrl_f, f]); ctrl_p = np.concatenate([ctrl_p, p])
            self_agent, self_critic = retrain(seed, world, pool_f, pool_p, keep["walks"])
            evaluate(self_agent, self_critic, world, f"self r{r}", seed, rows)
            ctrl_agent, ctrl_critic = retrain(seed, world, ctrl_f, ctrl_p, keep["walks"])
            evaluate(ctrl_agent, ctrl_critic, world, f"control r{r}", seed, rows)
        print(f"  seed {seed}: pool {len(pool_f)} records ({time.time() - t:.0f}s)", flush=True)

    print("\nSUMMARY (mean over seeds; wall-goal pins = % of the 70 wall goals)")
    print(f"  {'arm':12s} {'reached':>8s} {'wall-goal pins':>15s} {'per seed':>32s} {'flattery wall':>14s} {'open':>6s}")
    for tag, ss in rows.items():
        wp = np.array([s["_wall_pins"] for s in ss]) * 100
        print(f"  {tag:12s} {np.mean([s['all'][0] for s in ss]) * 100:7.1f}% {wp.mean():8.1f} ± {wp.std():4.1f}  "
              f"{' / '.join(f'{v:4.1f}' for v in wp):>32s} {np.mean([s['_flat_wall'] for s in ss]):+13.2f} "
              f"{np.mean([s['_flat_open'] for s in ss]):+6.2f}")
    a = np.array([s["_wall_pins"] for s in rows[f"self r{ROUNDS}"]]) * 100
    b = np.array([s["_wall_pins"] for s in rows[f"control r{ROUNDS}"]]) * 100
    print(f"\nDROP RULE: round {ROUNDS} self vs control: mean drop {np.mean(b - a):+.1f} points (need >= 3), "
          f"lower in {(a < b).sum()} of 5 seeds (need >= 4) -> {'KEEP' if np.mean(b - a) >= 3 and (a < b).sum() >= 4 else 'DROP'}")
    for tag in ["round 0", f"self r{ROUNDS}", f"control r{ROUNDS}"]:
        report(tag, rows[tag])
