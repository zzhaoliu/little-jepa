"""E53 item 10 (2026-12-08, the learner: run both): why does planning fail with a latent that has the angle?
Does the predictor's imagined future drift from reality, and more on the PLANNER's moves than on recorded moves?

For one model (a checkpoint of e53_sigreg.py), in world units through a state probe:
  probe   an MLP (2 x 256) from z to (pusher x, y, T x, y, cos, sin), fit on every 5th frame of the training data.
  planner moves   the 50 evaluation tasks, LeWM's protocol (MPC + CEM, as jepa/evaluation/push_t.py); at each of the 10
                  replans, imagine the 5 moves about to be executed: z^_{t+5} = rollout(z_{t-1}, z_t, a_{t-1}, m_1..m_5);
                  execute them; encode the real frame: z_{t+5} = E(o_{t+5}). 500 cases.
  recorded moves  the 400 held-out trajectories: the same 5-move rollout from frames 0-1 with the recorded moves, vs frame 6.
Per case: T position error of probe(z^_{t+5}) vs the true state ("imagined"), and of probe(z_{t+5}) vs the true state
("encoded": the probe's own floor). Also the angle error, the pusher error, and whether the T moved (> 2 u or > 2 deg).
Rule (set before running): predictor implicated if the imagined T error on planner moves where the T moved is >= 2x the
encoded floor AND >= 20 u (the success tolerance). It fails on planner moves specifically if that error is also >= 1.5x the
recorded-move error for moved-T cases. Otherwise: the predictor is not the first suspect; look at the cost and the planner.
Run: PYTHONPATH=. .venv/bin/python experiments/push_t/e53_predictor_check.py out/cache/pusht/e53_sigreg_80000_seed0.pt"""
import sys, json, numpy as np, torch
sys.path.insert(0, "experiments/push_t")
from e52_data import ours_sets, zs, dev, C
from jepa.models.world_model import WorldModel
from jepa.worlds.push_t import PushTWorld, _set
from jepa.data.push_t import MOVE_SCALE
from jepa.planning.cem import cem_history

T = lambda x: torch.from_numpy(np.asarray(x, np.float32)).to(dev)
Y = lambda s: np.column_stack([s[:, 0], s[:, 1], s[:, 4], s[:, 5], np.cos(s[:, 6]), np.sin(s[:, 6])])


def fit_probe(zf, sf, steps=3000):
    torch.manual_seed(0); y = Y(sf).astype(np.float32); mu, sd = y.mean(0), y.std(0) + 1e-8
    net = torch.nn.Sequential(torch.nn.Linear(zf.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, 6))
    opt = torch.optim.Adam(net.parameters(), 1e-3); X, Yt = torch.from_numpy(zf.astype(np.float32)), torch.from_numpy((y - mu) / sd)
    for _ in range(steps):
        k = torch.randint(0, len(X), (256,)); loss = ((net(X[k]) - Yt[k]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return lambda z: net(torch.from_numpy(np.asarray(z, np.float32))).detach().numpy() * sd + mu


def errors(p, s):
    """p: probe outputs (N, 6); s: true states (N, 7) -> T position error (u), angle error (deg), pusher error (u)."""
    dT = np.linalg.norm(p[:, 2:4] - s[:, 4:6], axis=1)
    da = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(p[:, 5], p[:, 4]) - s[:, 6])))))
    dp = np.linalg.norm(p[:, 0:2] - s[:, 0:2], axis=1)
    return dT, da, dp


@torch.no_grad()
def planner_cases(wm, tasks):
    torch.manual_seed(0); wm.enc.eval(); wm.pred.eval()
    world = PushTWorld(seed=0); n = len(tasks["start"]); world.reset(n, start=tasks["start"])
    for (space, pusher, tee), s in zip(world._bodies, tasks["start"]):
        _set(pusher, tee, s)
    frame = T(world.render(world.true_state()))
    z_goal = wm.enc(T(tasks["goal_frame"] / 255.0))
    z_prev = wm.enc(T(tasks["start_frames"][:, -2] / 255.0))
    a_prev = T(tasks["prev_moves"][:, -1:].reshape(n, 2) / MOVE_SCALE)
    out = dict(zhat=[], z=[], s=[], s0=[])
    for k in range(10):
        z_now = wm.enc(frame); s0 = world.true_state()
        plan = cem_history(wm, z_prev, z_now, a_prev, z_goal)                       # (n, 25, 2)
        moves = torch.cat([a_prev[:, None], plan[:, :5]], 1)                        # a_{t-1}, m_1..m_5
        zhat = wm.rollout(z_prev, z_now, moves)[:, -1]
        for j in range(5):
            frames = world.respond(plan[:, j].cpu().numpy() * MOVE_SCALE); f_before, frame = frame, T(frames[:, 1])
        z_prev, a_prev = wm.enc(f_before), plan[:, 4]
        out["zhat"].append(zhat.cpu().numpy()); out["z"].append(wm.enc(frame).cpu().numpy())
        out["s"].append(world.true_state()); out["s0"].append(s0)
    return {k: np.concatenate(v) for k, v in out.items()}


@torch.no_grad()
def recorded_cases(wm, he):
    f, a, s = he["frames"], he["actions"], he["states"]
    z0, z1 = wm.enc(T(f[:, 0] / 255.0)), wm.enc(T(f[:, 1] / 255.0))
    zhat = wm.rollout(z0, z1, T(a[:, 0:6] / MOVE_SCALE))[:, -1]                  # a_0 .. a_5 -> z^_6
    return dict(zhat=zhat.cpu().numpy(), z=zs(wm, f[:, 6]), s=s[:, 6], s0=s[:, 1])


def summary(name, c, probe):
    moved = (np.linalg.norm(c["s"][:, 4:6] - c["s0"][:, 4:6], axis=1) > 2) | \
            (np.degrees(np.abs(np.angle(np.exp(1j * (c["s"][:, 6] - c["s0"][:, 6]))))) > 2)
    im, en = errors(probe(c["zhat"]), c["s"]), errors(probe(c["z"]), c["s"])
    r = {}
    for part, m in [("all", np.ones(len(moved), bool)), ("T moved", moved), ("T still", ~moved)]:
        if m.sum() == 0:
            continue
        r[part] = dict(n=int(m.sum()), **{f"{w}_{q}": float(np.median(e[i][m])) for w, e in [("imagined", im), ("encoded", en)]
                                          for i, q in enumerate(["T_u", "angle_deg", "pusher_u"])})
        x = r[part]
        print(f"RES {name:15s} {part:8s} n {x['n']:4d} | T position imagined {x['imagined_T_u']:5.1f} u, encoded {x['encoded_T_u']:5.1f} u"
              f" | angle {x['imagined_angle_deg']:4.1f} vs {x['encoded_angle_deg']:4.1f} deg"
              f" | pusher {x['imagined_pusher_u']:5.1f} vs {x['encoded_pusher_u']:5.1f} u", flush=True)
    return r


def main():
    ck = sys.argv[1]
    wm = WorldModel(device=dev, D=192, head="bn", head_hidden=2048, n_dirs=1024)
    sd = torch.load(ck, map_location=dev); wm.enc.load_state_dict(sd["enc"]); wm.pred.load_state_dict(sd["pred"])
    tr, _ = ours_sets(); he = dict(np.load(C + "held_s777.npz")); tasks = dict(np.load(C + "eval_tasks.npz"))
    probe = fit_probe(zs(wm, tr["frames"][:, ::5].reshape(-1, 3, 64, 64)), tr["states"][:, ::5].reshape(-1, 7))
    res = dict(recorded=summary("recorded moves", recorded_cases(wm, he), probe),
               planner=summary("planner moves", planner_cases(wm, tasks), probe))
    json.dump(res, open("out/e53_predictor_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
