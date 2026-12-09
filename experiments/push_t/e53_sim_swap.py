"""E53 item 16 (2026-12-09, the learner: run it). Swap the real simulator in for the predictor: which part fails, search,
predictor or cost? Proposal and rule: PUSH-T.md E53 item 16.
  S-true:   futures from the simulator, scored by the true distance D(s, g) = max(|(pusher, T) - goal's| / 20 u, angle / 20 deg)
  S-latent: futures from the simulator, scored by the latent cost c = ||E(o_end) - E(o_goal)||^2 (E53 100k encoder, 64 px)
Everything else as our planner (jepa/planning/cem.py cem_history, jepa/evaluation/push_t.py evaluate): 300 candidates of 25
moves in [-1, 1] x 100 u, 30 rounds, keep 30, refit mean and spread (floor 0.05), score the END state only; execute 5 moves,
replan, 50 moves; success = D < 1 at any move. Tasks: the first 20 of out/cache/pusht/eval_tasks.npz.
Each candidate is simulated in its own fresh physics space for all 25 moves, starting from the executed world's current
pusher and T poses AND velocities (T velocity and spin included, read from the live bodies).
Rule (set before): stage 1 S-true >= 70% -> search adequate, go on; < 30% -> stop (the search is the bottleneck);
between -> go on, read stage 2 relative to it. Stage 2 S-latent >= 50% -> predictor is the main cause; <= 10% -> the latent
cost is the cause; between -> both.
true21 (2026-12-09, E53 item 19, the learner: run it): S-true with LeWM's move size: the starting spread of each move is
0.21 (x 100 u = 21 u, LeWM's: it samples N(0, 1) in the data's standardised units, std 0.21 of its 100 u scale) instead of 1.
Rule (set before): >= 70% success -> move size is the main cause of S-true's 35%; <= 45% -> not (look for a bug); between: partly.
lewm21 (2026-12-09, E53 item 20, the learner: run it): S-true with LeWM's move size on LeWM's OWN tasks: 20 of its 630
recorded runs (seed-0 runs, tasks 0, 10, ..., 190; start = its recorded first state, goal = the expert's state 25 steps later,
both converted to our order; out/e53_viz_lewm.npz). Rule (set before): >= 80% no bug, our tasks are harder; <= 50% something
in our simulator or planner is wrong; between: partly.
Run: PYTHONPATH=. .venv/bin/python experiments/push_t/e53_sim_swap.py true|latent [n_tasks] [workers] -> out/e53_sim_swap_<arm>.npz"""
import sys, time
import numpy as np
from multiprocessing import Pool

C = "out/cache/pusht/"
S, E, R, H, EXEC, BUDGET, MOVE = 300, 30, 30, 25, 5, 50, 100.0


def D(s, g):
    pos = np.hypot(np.linalg.norm(s[..., 0:2] - g[0:2], axis=-1), np.linalg.norm(s[..., 4:6] - g[4:6], axis=-1))
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (s[..., 6] - g[6])))))
    return np.maximum(pos / 20, ang / 20)


def load_tasks(arm):
    if arm == "lewm21":
        V = np.load("out/e53_viz_lewm.npz"); idx = np.arange(0, 200, 10)                # seed-0 runs are the first 210
        return dict(start=V["state"][idx, 0], goal=V["goal"][idx])
    return dict(np.load(C + "eval_tasks.npz"))


def task(args):
    k, arm = args
    if arm == "latent":
        import torch
        torch.set_num_threads(1)
    from jepa.worlds.push_t import PushTWorld, _space, _set, _ticks, _get, TICKS, dino_wm_success
    tasks = load_tasks(arm); g = tasks["goal"][k]
    world = PushTWorld(seed=0)
    if arm == "latent":
        from jepa.models.world_model import WorldModel
        wm = WorldModel(device="cpu", D=192, head="bn", head_hidden=2048)
        wm.enc.load_state_dict(torch.load(C + "e53_sigreg_100000_seed0.pt", map_location="cpu")["enc"]); wm.train_mode(False)
        enc = lambda st: wm.enc(torch.as_tensor(world.render(st))).numpy()
        with torch.no_grad():
            zg = wm.enc(torch.as_tensor(tasks["goal_frame"][k:k + 1] / 255.0, dtype=torch.float32)).numpy()[0]

    def simulate(acts):                                    # acts (S, H, 2) in [-1, 1] -> end states (S, 7)
        _, p0, t0 = world._bodies[0]
        out = np.empty((len(acts), 7))
        for i, seq in enumerate(acts):
            space, pusher, tee = _space(); _set(pusher, tee, _get(p0, t0))
            tee.velocity, tee.angular_velocity = t0.velocity, t0.angular_velocity
            for a in seq:
                _ticks(space, pusher, world.target(np.array(pusher.position), a * MOVE), TICKS)
            out[i] = _get(pusher, tee)
        return out

    rng = np.random.default_rng(k)
    world.reset(1, start=tasks["start"][k:k + 1])
    _set(world._bodies[0][1], world._bodies[0][2], tasks["start"][k])
    traj, hit = [world.true_state()[0]], False
    for _ in range(0, BUDGET, EXEC):
        mu, sd = np.zeros((H, 2)), np.full((H, 2), 0.21 if arm in ("true21", "lewm21") else 1.0)
        for _ in range(R):
            acts = np.clip(mu + sd * rng.standard_normal((S, H, 2)), -1, 1)
            end = simulate(acts)
            if arm in ("true", "true21", "lewm21"):
                cost = D(end, g)
            else:
                with torch.no_grad():
                    cost = ((enc(end) - zg) ** 2).sum(1)
            el = acts[np.argsort(cost)[:E]]
            mu, sd = el.mean(0), np.maximum(el.std(0, ddof=1), 0.05)
        for a in mu[:EXEC]:
            world.respond(a[None] * MOVE)
            s = world.true_state(); traj.append(s[0]); hit |= bool(dino_wm_success(s, g[None])[0])
    traj = np.array(traj)
    return k, hit, traj


if __name__ == "__main__":
    arm = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 20; w = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    t0 = time.time(); res = []
    with Pool(w) as pool:
        for k, hit, traj in pool.imap_unordered(task, [(k, arm) for k in range(n)]):
            g = load_tasks(arm)["goal"][k]; d = D(traj, g)
            res.append((k, hit, traj))
            print(f"RES task {k:2d}: success {hit} | start D {d[0]:.1f} -> closest {d.min():.2f}, end {d[-1]:.2f} | "
                  f"{time.time() - t0:.0f} s", flush=True)
    res.sort(key=lambda r: r[0])
    succ = np.array([r[1] for r in res]); trajs = np.stack([r[2] for r in res])
    np.savez(f"out/e53_sim_swap_{arm}.npz", success=succ, states=trajs, tasks=np.arange(n))
    print(f"RES {arm}: success {succ.mean():.0%} ({succ.sum()}/{n}) | {time.time() - t0:.0f} s", flush=True)
