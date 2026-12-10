"""E53 item 28, planning arms of the resolution test (2026-12-10, the learner: "plan at 20k"), with LeWM's planning loop ported
into jepa/planning/cem_lewm.py (identical plans to stable_worldmodel's CEMSolver, item 29). Runs on the Pod, our venv only.
Config as LeWM's Push-T eval (items 21-22): 5 blocks x 5 moves, all 25 executed then replan, 50 moves; 300 samples, 30 steps,
top 30, seed 42. Tasks: the 20 LeWM tasks of items 20-23 (experiments/push_t/lewm_tasks20.json). Success: D < 1 at any move.
  full      our encoder + our predictor (HistPredictor, chained 25 moves), cost ||last imagined latent - E(goal)||^2
  enc_only  futures from the simulator, cost ||E(simulated end frame) - E(goal)||^2: the encoder alone, no predictor
Encoders: e53_res_{r64,r224}_{STEP}_seed0.pt; frames drawn at the arm's size. References: LeWM 70%, simulator + D 90%.
Rule (set before, item 28): r224 beats r64 by >= 25 points in either arm -> resolution is a culprit; within 10 -> not shown.
Added (E53 item 31): RES lr64 / lr224 = the LeWM-recipe arms (e53_lrec_*): LeWM's predictor at frameskip 5, rolled out as
LeWM: one step per 5-move block, on the last 3 latents (5 moves apart) and their blocks; after a plan, the history is the
frames at moves 15, 20, 25 and the blocks of moves 15-19 and 20-24.
Added (E53 item 33): RES mv_emb / mv_ctrl = the move-input test (e53_mv_*): 64 px, HistPredictor with embedded moves / unchanged.
Run: PYTHONPATH=. python experiments/push_t/e53_res_planning.py ARM(full|enc_only) RES(r64|r224|lr64|lr224|mv_emb|mv_ctrl) STEP [workers]"""
import sys, json, time, numpy as np
import multiprocessing as mp

H, BLOCK, BUDGET, MOVE = 5, 5, 50, 100.0


def D(s, g):
    pos = np.hypot(np.linalg.norm(s[..., 0:2] - g[0:2], axis=-1), np.linalg.norm(s[..., 4:6] - g[4:6], axis=-1))
    return np.maximum(pos / 20, np.degrees(np.abs(np.angle(np.exp(1j * (s[..., 6] - g[6]))))) / 20)


def task(args):
    k, arm, resn, step = args
    import torch
    from jepa.models.world_model import WorldModel
    from jepa.worlds.push_t import PushTWorld, _space, _set, _ticks, _get, TICKS
    from jepa.planning.cem_lewm import LeWMCEM, to_moves
    from jepa.tools.device import pick
    import os
    torch.set_num_threads(1); dev = os.environ.get("DEV") or pick()   # DEV=cpu: the Mac's CPU (GPU memory is small)
    Tk = json.load(open("experiments/push_t/lewm_tasks20.json")); start, g = np.array(Tk["start"][k]), np.array(Tk["goal"][k])
    lrec = resn.startswith("lr"); mv = resn.startswith("mv_"); res = 64 if mv else int(resn[2:] if lrec else resn[1:])
    wm = WorldModel(device=dev, D=192, head="bn", head_hidden=2048, res=res, pool=4 if res != 64 else None,
                    **(dict(predictor="lewm", fs=5) if lrec else dict(predictor="hist_emb") if resn == "mv_emb" else {}))
    pre = "e53_lrec" if lrec else "e53_mv" if mv else "e53_res"; name = resn[3:] if mv else resn
    sd = torch.load(f"out/cache/pusht/{pre}_{name}_{step}_seed0.pt", map_location=dev, weights_only=False)   # lrec: optimiser state
    wm.enc.load_state_dict(sd["enc"]); wm.pred.load_state_dict(sd["pred"]); wm.train_mode(False)
    world = PushTWorld(seed=0, res=res); world.reset(1, start=start[None]); _set(world._bodies[0][1], world._bodies[0][2], start)
    E = lambda st: wm.enc(torch.as_tensor(world.render(st), device=dev))
    cem = LeWMCEM(seed=42, device=dev)
    with torch.no_grad():
        zg = E(g[None]); s0 = world.true_state(); zp, z, ap = E(s0), E(s0), torch.zeros(1, 2, device=dev)
        zh, ah = z[:, None], torch.zeros(1, 0, 2 * BLOCK, device=dev)                 # LeWM predictor history (lrec)
        traj, hit = [s0[0]], False
        for _ in range(BUDGET // (H * BLOCK)):
            if arm == "full" and lrec:
                def cost(c):                        # LeWM's rollout: 5 steps of one 5-move block each
                    n = len(c); mv = (c.reshape(n, H * BLOCK, 2) * cem_std + cem_mean).reshape(n, H, 2 * BLOCK)
                    h, a_ = zh.expand(n, -1, -1), ah.expand(n, -1, -1)
                    for j in range(H):
                        a2 = torch.cat([a_, mv[:, j:j + 1]], 1)[:, -3:]
                        h = torch.cat([h, wm.pred(h[:, -3:], a2)[:, -1:]], 1)[:, -3:]
                        a_ = a2[:, -2:] if a2.shape[1] == 3 else a2
                    return ((h[:, -1] - zg) ** 2).sum(1)
            elif arm == "full":
                def cost(c):
                    n = len(c); mv = c.reshape(n, H * BLOCK, 2) * cem_std + cem_mean
                    roll = wm.rollout(zp.expand(n, -1), z.expand(n, -1), torch.cat([ap.expand(n, 2)[:, None], mv], 1))
                    return ((roll[:, -1] - zg) ** 2).sum(1)
            else:
                def cost(c):
                    _, p0, t0 = world._bodies[0]; mv = (c.reshape(len(c), H * BLOCK, 2) * cem_std + cem_mean).cpu().numpy()
                    ends = np.empty((len(mv), 7))
                    for i, seq in enumerate(mv):
                        space, pusher, tee = _space(); _set(pusher, tee, _get(p0, t0))
                        tee.velocity, tee.angular_velocity = t0.velocity, t0.angular_velocity
                        for a in seq:
                            _ticks(space, pusher, world.target(np.array(pusher.position), a * MOVE), TICKS)
                        ends[i] = _get(pusher, tee)
                    return ((E(ends) - zg) ** 2).sum(1)
            plan = to_moves(cem.plan(cost), BLOCK).cpu().numpy()
            hist = []
            for i, a in enumerate(plan):
                if i == len(plan) - 1:
                    zp = E(world.true_state())
                if i in (H * BLOCK - 10, H * BLOCK - 5):
                    hist.append(E(world.true_state()))
                world.respond(a[None] * MOVE); s = world.true_state(); traj.append(s[0]); hit |= bool(D(s[0], g) < 1)
            z, ap = E(world.true_state()), torch.as_tensor(plan[-1:], dtype=torch.float32, device=dev)
            zh = torch.stack(hist + [z], 1)
            ah = torch.as_tensor(plan[-10:].reshape(1, 2, 2 * BLOCK), dtype=torch.float32, device=dev)
    return k, hit, np.array(traj)


def init():
    import torch
    from jepa.planning.cem_lewm import LEWM_MOVE_MEAN, LEWM_MOVE_STD
    from jepa.tools.device import pick
    global cem_mean, cem_std
    import os
    d = os.environ.get("DEV") or pick()
    cem_mean = torch.tensor(LEWM_MOVE_MEAN, device=d); cem_std = torch.tensor(LEWM_MOVE_STD, device=d)


if __name__ == "__main__":
    arm, resn, step = sys.argv[1], sys.argv[2], int(sys.argv[3]); w = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    Tk = json.load(open("experiments/push_t/lewm_tasks20.json")); t0 = time.time(); res = []
    with mp.get_context("spawn").Pool(w, initializer=init) as pool:
        for k, hit, traj in pool.imap_unordered(task, [(k, arm, resn, step) for k in range(20)]):
            d = D(traj, np.array(Tk["goal"][k])); res.append((k, hit, d.min()))
            print(f"RES {arm} {resn} {step} task {k:2d}: success {hit} (LeWM {bool(Tk['lewm_success'][k])}) | start D {d[0]:.1f} -> "
                  f"closest {d.min():.2f} | {time.time() - t0:.0f} s", flush=True)
    s = np.array([r[1] for r in sorted(res)])
    print(f"RES SUMMARY {arm} {resn} {step}: success {s.mean():.0%} ({s.sum()}/20) | closest D median "
          f"{np.median([r[2] for r in res]):.2f} | {time.time() - t0:.0f} s", flush=True)
