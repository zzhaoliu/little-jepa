"""E53 item 21 (2026-12-09, the learner: "run LeWM's own solver code on our simulator with D"). Is it our planning loop, or the
score D? LeWM's CEMSolver (stable_worldmodel.solver.cem, unmodified, imported from the le-wm venv) plans with:
  model  = our simulator (jepa.worlds.push_t; verified against LeWM's records, item 20): each candidate is simulated 25 moves
           from the current pose and velocities, scored by D(end, goal) = max(|(pusher, T) - goal's| / 20 u, angle / 20 deg)
  config = LeWM's eval (config/eval/pusht.yaml, solver/cem.yaml): horizon 5 blocks x action_block 5 = 25 moves, receding
           horizon 5 blocks (all 25 executed, then replan: 2 plans in the 50-move budget), 300 samples, var_scale 1,
           30 steps, top 30, seed 42; candidates in standardised move units, converted back with LeWM's expert data stats
           (mean, std of pusht_expert_train actions) and x 100 u, as its policy's inverse_transform and env action_scale.
Tasks: item 20's 20 LeWM tasks (LeWM 70%, our loop with D 30%). Success: D < 1 at any move.
Rule (set before): >= 60% -> our planning loop is at fault (bisect it: replanning, CEM details); <= 40% -> LeWM's loop
fails with D too, so the score D is at fault; between: both.
Run: PYTHONPATH=. ~/Projects/le-wm/.venv/bin/python experiments/push_t/e53_lewm_solver.py [workers] -> out/e53_lewm_solver.npz"""
import sys, time
from types import SimpleNamespace
from multiprocessing import Pool
import numpy as np

MEAN, STD = np.array([-0.021, 0.013]), np.array([0.209, 0.213])        # pusht_expert_train actions (item 19)
H, BLOCK, BUDGET, MOVE = 5, 5, 50, 100.0


def D(s, g):
    pos = np.hypot(np.linalg.norm(s[..., 0:2] - g[0:2], axis=-1), np.linalg.norm(s[..., 4:6] - g[4:6], axis=-1))
    return np.maximum(pos / 20, np.degrees(np.abs(np.angle(np.exp(1j * (s[..., 6] - g[6]))))) / 20)


def task(k):
    import torch
    import gymnasium as gym
    from stable_worldmodel.solver.cem import CEMSolver
    from jepa.worlds.push_t import PushTWorld, _space, _set, _ticks, _get, TICKS
    torch.set_num_threads(1)
    V = np.load("out/e53_viz_lewm.npz"); idx = np.arange(0, 200, 10)
    start, g = V["state"][idx[k], 0], V["goal"][idx[k]]
    world = PushTWorld(seed=0)
    world.reset(1, start=start[None]); _set(world._bodies[0][1], world._bodies[0][2], start)

    class SimModel(torch.nn.Module):                     # LeWM's Costable protocol: get_cost(info_dict, candidates) -> (B, N)
        def get_cost(self, info_dict, cand):
            _, p0, t0 = world._bodies[0]
            moves = cand[0].reshape(cand.shape[1], H * BLOCK, 2).cpu().numpy() * STD + MEAN     # (N, 25, 2) env units
            ends = np.empty((len(moves), 7))
            for i, seq in enumerate(moves):
                space, pusher, tee = _space(); _set(pusher, tee, _get(p0, t0))
                tee.velocity, tee.angular_velocity = t0.velocity, t0.angular_velocity
                for a in seq:
                    _ticks(space, pusher, world.target(np.array(pusher.position), a * MOVE), TICKS)
                ends[i] = _get(pusher, tee)
            return torch.as_tensor(D(ends, g), dtype=torch.float32)[None]

    solver = CEMSolver(SimModel(), batch_size=1, num_samples=300, var_scale=1.0, n_steps=30, topk=30, device="cpu", seed=42)
    solver.configure(action_space=gym.spaces.Box(-np.inf, np.inf, (1, 2)), n_envs=1,
                     config=SimpleNamespace(horizon=H, action_block=BLOCK))
    traj, hit = [world.true_state()[0]], False
    for _ in range(BUDGET // (H * BLOCK)):
        plan = solver({"state": torch.zeros(1, 1)})["actions"][0].reshape(H * BLOCK, 2).numpy() * STD + MEAN
        for a in plan:
            world.respond(a[None] * MOVE); s = world.true_state()[0]; traj.append(s); hit |= bool(D(s, g) < 1)
    return k, hit, np.array(traj)


if __name__ == "__main__":
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 3; t0 = time.time(); res = []
    V = np.load("out/e53_viz_lewm.npz"); idx = np.arange(0, 200, 10)
    with Pool(w) as pool:
        for k, hit, traj in pool.imap_unordered(task, range(20)):
            d = D(traj, V["goal"][idx[k]]); res.append((k, hit, traj))
            print(f"RES task {k:2d}: success {hit} (LeWM {bool(V['success'][idx[k]])}) | start D {d[0]:.1f} -> closest {d.min():.2f}, "
                  f"end {d[-1]:.2f} | {time.time() - t0:.0f} s", flush=True)
    res.sort(key=lambda r: r[0]); succ = np.array([r[1] for r in res])
    np.savez("out/e53_lewm_solver.npz", success=succ, states=np.stack([r[2] for r in res]))
    print(f"RES LeWM solver + our simulator + D: success {succ.mean():.0%} ({succ.sum()}/20) | {time.time() - t0:.0f} s", flush=True)
