"""E53 item 22 (2026-12-09, the learner: "use the same cost and planner as LeWM, swap in our own encoder and predictor").
LeWM's CEMSolver, unmodified, with LeWM's eval config (as item 21: 5 blocks x 5 moves, all 25 executed, 2 plans in 50 moves,
300 samples, var_scale 1, 30 steps, top 30, seed 42, moves in standardised units -> LeWM's expert stats). LeWM's cost:
||last imagined latent - E(goal frame)||^2 (le-wm jepa.py criterion). World model slot: OUR encoder + predictor:
  e53_100k: E53 (LeWM's SIGReg, D 192, our CNN at 64 px, our HistPredictor, frameskip 1), 100k steps
  bringup:  the bring-up model (D 16, our SIGReg), 30k steps
Frames: our renderer at 64 px (what our encoder was trained on). Our predictor is chained 25 times (one move each); its
history at the start: previous frame = start frame, previous move = 0 (LeWM's tasks start from a still state).
Tasks: item 20/21's 20 LeWM tasks. References on the same tasks: LeWM's whole system 70%, LeWM's solver + simulator + D 90%.
Rule (set before): our models with LeWM's planner and cost >= 50% -> close to LeWM's models (work on precision); <= 20% ->
far worse (work on the predictor first, item 17); between: partly. Limits: 20 tasks; our models never saw expert data;
our 64 px vs LeWM's 224 px.
Added (E53 item 23, 2026-12-09, the learner: "do 1 when pred2 finishes"): arms pred / pred2 = the E53 setting with LeWM's
predictor (item 14: our Adam 3e-4; item 18: LeWM's AdamW 5e-5 + warm-up + cosine), 40k steps. LeWM's predictor is rolled
out as LeWM's: each step sees the last 3 latents and their moves (causal transformer), its last output is the next latent.
Rule (set before): a pred arm >= 30 points above E53 100k's 10% (>= 40%) -> LeWM's predictor is a large part of our gap;
within 10 points of 10% -> it is not (look at the encoder/latent); between: partly.
Run: PYTHONPATH=. ~/Projects/le-wm/.venv/bin/python experiments/push_t/e53_ours_in_lewm_solver.py ARM [workers]"""
import sys, time
from types import SimpleNamespace
from multiprocessing import Pool
import numpy as np

MEAN, STD = np.array([-0.021, 0.013]), np.array([0.209, 0.213])
H, BLOCK, BUDGET, MOVE = 5, 5, 50, 100.0
C = "out/cache/pusht/"
ARMS = {"e53_100k": ("e53_sigreg_100000_seed0.pt", dict(D=192, head="bn", head_hidden=2048)),
        "bringup": ("bringup_30000_seed0.pt", {}),
        "pred": ("e53_pred_40000_seed0.pt", dict(D=192, head="bn", head_hidden=2048, predictor="lewm")),
        "pred2": ("e53_pred2_40000_seed0.pt", dict(D=192, head="bn", head_hidden=2048, predictor="lewm")),
        # E53 item 28 (resolution test): checkpoints copied home from the cloud into out/cache/pusht/
        "r64": ("e53_res_r64_40000_seed0.pt", dict(D=192, head="bn", head_hidden=2048)),
        "r224": ("e53_res_r224_40000_seed0.pt", dict(D=192, head="bn", head_hidden=2048, res=224, pool=4))}


def D(s, g):
    pos = np.hypot(np.linalg.norm(s[..., 0:2] - g[0:2], axis=-1), np.linalg.norm(s[..., 4:6] - g[4:6], axis=-1))
    return np.maximum(pos / 20, np.degrees(np.abs(np.angle(np.exp(1j * (s[..., 6] - g[6]))))) / 20)


def task(args):
    k, arm = args
    import torch
    import gymnasium as gym
    from stable_worldmodel.solver.cem import CEMSolver
    from jepa.worlds.push_t import PushTWorld, _set
    from jepa.models.world_model import WorldModel
    torch.set_num_threads(1)
    V = np.load("out/e53_viz_lewm.npz"); idx = np.arange(0, 200, 10)
    start, g = V["state"][idx[k], 0], V["goal"][idx[k]]
    ck, kw = ARMS[arm]
    wm = WorldModel(device="cpu", **kw); sd = torch.load(C + ck, map_location="cpu")
    wm.enc.load_state_dict(sd["enc"]); wm.pred.load_state_dict(sd["pred"]); wm.train_mode(False)
    world = PushTWorld(seed=0, res=kw.get("res", 64))
    world.reset(1, start=start[None]); _set(world._bodies[0][1], world._bodies[0][2], start)
    E = lambda st: wm.enc(torch.as_tensor(world.render(st)))
    T_ = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
    meanT, stdT = T_(MEAN), T_(STD)
    st = {}

    class Ours(torch.nn.Module):                         # LeWM's Costable protocol, our encoder + predictor inside
        def __init__(self):
            super().__init__(); self.enc, self.pred = wm.enc, wm.pred

        def get_cost(self, info_dict, cand):
            n = cand.shape[1]
            moves = cand[0].reshape(n, H * BLOCK, 2) * stdT + meanT                 # env units = our predictor's move units
            if wm.kind == "lewm":                           # LeWM's rollout: last 3 latents + their moves -> next latent
                zh, ah = st["zh"].expand(n, -1, -1), st["ah"].expand(n, -1, -1)
                for j in range(H * BLOCK):
                    ah = torch.cat([ah, moves[:, j:j + 1]], 1)[:, -3:]
                    nz = wm.pred(zh[:, -3:], ah)[:, -1:]
                    zh = torch.cat([zh, nz], 1)[:, -3:]; ah = ah[:, -2:] if ah.shape[1] == 3 else ah
                return ((zh[:, -1] - st["zg"]) ** 2).sum(1)[None]
            roll = wm.rollout(st["zp"].expand(n, -1), st["z"].expand(n, -1), torch.cat([st["ap"].expand(n, 1, 2), moves], 1))
            return ((roll[:, -1] - st["zg"]) ** 2).sum(1)[None]                    # LeWM's criterion

    solver = CEMSolver(Ours(), batch_size=1, num_samples=300, var_scale=1.0, n_steps=30, topk=30, device="cpu", seed=42)
    solver.configure(action_space=gym.spaces.Box(-np.inf, np.inf, (1, 2)), n_envs=1, config=SimpleNamespace(horizon=H, action_block=BLOCK))
    with torch.no_grad():
        s0 = world.true_state()
        st.update(zg=E(g[None]), z=E(s0), zp=E(s0), ap=torch.zeros(1, 1, 2), zh=E(s0)[:, None], ah=torch.zeros(1, 0, 2))
        traj, hit = [s0[0]], False
        for _ in range(BUDGET // (H * BLOCK)):
            plan = solver({"state": torch.zeros(1, 1)})["actions"][0].reshape(H * BLOCK, 2).numpy() * STD + MEAN
            fr = []
            for i, a in enumerate(plan):
                if i == len(plan) - 1:
                    st["zp"] = E(world.true_state())
                if i >= len(plan) - 2:
                    fr.append(E(world.true_state()))
                world.respond(a[None] * MOVE); s = world.true_state(); traj.append(s[0]); hit |= bool(D(s[0], g) < 1)
            st.update(z=E(world.true_state()), ap=T_(plan[-1]).view(1, 1, 2))
            st.update(zh=torch.stack(fr + [st["z"]], 1), ah=T_(plan[-2:]).view(1, 2, 2))   # frames 23-25, moves after 23, 24
    return k, hit, np.array(traj)


if __name__ == "__main__":
    arm = sys.argv[1]; w = int(sys.argv[2]) if len(sys.argv) > 2 else 3; t0 = time.time(); res = []
    V = np.load("out/e53_viz_lewm.npz"); idx = np.arange(0, 200, 10)
    with Pool(w) as pool:
        for k, hit, traj in pool.imap_unordered(task, [(k, arm) for k in range(20)]):
            d = D(traj, V["goal"][idx[k]]); res.append((k, hit, traj))
            print(f"RES {arm} task {k:2d}: success {hit} (LeWM {bool(V['success'][idx[k]])}) | start D {d[0]:.1f} -> closest "
                  f"{d.min():.2f}, end {d[-1]:.2f} | {time.time() - t0:.0f} s", flush=True)
    res.sort(key=lambda r: r[0]); succ = np.array([r[1] for r in res]); trajs = np.stack([r[2] for r in res])
    np.savez(f"out/e53_ours_in_lewm_solver_{arm}.npz", success=succ, states=trajs)
    print(f"RES {arm} in LeWM's solver + LeWM's cost: success {succ.mean():.0%} ({succ.sum()}/20) | closest D median "
          f"{np.median([D(r[2], V['goal'][idx[r[0]]]).min() for r in res]):.2f} | {time.time() - t0:.0f} s", flush=True)
