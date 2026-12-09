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
Added (E53 item 28, the resolution test): `latent ARM` = the same, but scored by OUR encoder's latent cost
||E(o_end) - E(o_goal)||^2 instead of D (the encoder-only arm: true futures, our encoder, no predictor), ARM in r64 / r224.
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


def task(k, enc_arm=None):
    import torch
    import gymnasium as gym
    from stable_worldmodel.solver.cem import CEMSolver
    from jepa.worlds.push_t import PushTWorld, _space, _set, _ticks, _get, TICKS
    torch.set_num_threads(1)
    V = np.load("out/e53_viz_lewm.npz"); idx = np.arange(0, 200, 10)
    start, g = V["state"][idx[k], 0], V["goal"][idx[k]]
    res = 224 if enc_arm == "r224" else 64
    world = PushTWorld(seed=0, res=res)
    world.reset(1, start=start[None]); _set(world._bodies[0][1], world._bodies[0][2], start)
    if enc_arm:
        from jepa.models.world_model import WorldModel
        wm = WorldModel(device="cpu", D=192, head="bn", head_hidden=2048, res=res, pool=4 if res != 64 else None)
        wm.enc.load_state_dict(torch.load(f"out/cache/pusht/e53_res_{enc_arm}_40000_seed0.pt", map_location="cpu")["enc"])
        wm.train_mode(False)
        with torch.no_grad():
            zg = wm.enc(torch.as_tensor(world.render(g[None])))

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
            if enc_arm:
                with torch.no_grad():
                    return ((wm.enc(torch.as_tensor(world.render(ends))) - zg) ** 2).sum(1)[None]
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
    # usage: e53_lewm_solver.py [workers]            -> score D (item 21)
    #        e53_lewm_solver.py latent ARM [workers] -> our encoder's latent cost (item 28, ARM r64 / r224)
    from functools import partial
    enc_arm = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "latent" else None
    w = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 3; t0 = time.time(); res = []
    V = np.load("out/e53_viz_lewm.npz"); idx = np.arange(0, 200, 10); tag = f"latent_{enc_arm}" if enc_arm else "D"
    with Pool(w) as pool:
        for k, hit, traj in pool.imap_unordered(partial(task, enc_arm=enc_arm), range(20)):
            d = D(traj, V["goal"][idx[k]]); res.append((k, hit, traj))
            print(f"RES {tag} task {k:2d}: success {hit} (LeWM {bool(V['success'][idx[k]])}) | start D {d[0]:.1f} -> closest "
                  f"{d.min():.2f}, end {d[-1]:.2f} | {time.time() - t0:.0f} s", flush=True)
    res.sort(key=lambda r: r[0]); succ = np.array([r[1] for r in res])
    np.savez(f"out/e53_lewm_solver{'' if not enc_arm else '_' + tag}.npz", success=succ, states=np.stack([r[2] for r in res]))
    print(f"RES LeWM solver + our simulator + {tag}: success {succ.mean():.0%} ({succ.sum()}/20) | closest D median "
          f"{np.median([D(r[2], V['goal'][idx[r[0]]]).min() for r in res]):.2f} | {time.time() - t0:.0f} s", flush=True)
