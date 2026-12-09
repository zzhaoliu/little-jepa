"""E53 item 17 (2026-12-09, the learner: run 1). Does our predictor's error compound over the planner's 25 steps?
Model: E53 100k (our HistPredictor, frameskip 1: the planner chains it 25 times). CPU.
Part A, error by step k = 1..25 on 150 fresh trajectories (explore, seed 777, 27 moves; held out): imagined z^_k =
  rollout from (E(o_0), E(o_1)) with the recorded moves; read by an MLP probe (E51 recipe, fit on 20,000 training frames) ->
  median T position error (u) vs the true state. Floor: the probe on E(real o_k). Copy: the probe on E(o_1) (nothing moves).
Part B, what the planner needs: for the first 20 eval tasks, 300 random candidates (CEM's first round, N(0, 1) clipped)
  simulated from the task start; cost of each from (i) the predictor's imagined end and (ii) the encoded simulated end
  (= what S-latent used), both vs the encoded goal, at horizons 5, 10, 25. Spearman rho of (i) vs (ii) per task, median.
  rho 1 = the predictor ranks candidates as true futures would.
Rule (set before): compounding is implicated if part B's rho at H 25 < 0.5 while at H 5 >= 0.7, and part A's imagined T
error at k 25 >= 2x its value at k 5. If rho at H 5 < 0.5 already: wrong at short range too (not only compounding).
Added 2026-12-10 (E53 item 30, the learner: "run 2"): optional args CKPT RES (default the E53 100k at 64 px), e.g.
`e53_horizon.py out/cache/pusht/e53_res_r224_20000_seed0.pt 224`; frames are drawn at RES (part A redraws the fresh
trajectories' states; part B's goal and start frames are redrawn from the tasks' states, so both sizes see the same
states). Probe fit frames: explore_s0's states redrawn at RES (2,000 random frames).
Run: PYTHONPATH=. .venv/bin/python experiments/push_t/e53_horizon.py [CKPT RES] -> out/e53_horizon[_tag].json"""
import sys
import json
import numpy as np, torch
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from jepa.models.world_model import WorldModel
from jepa.worlds.push_t import PushTWorld, _space, _set, _ticks, _get, TICKS
from jepa.data.push_t import explore, MOVE_SCALE

C = "out/cache/pusht/"; torch.manual_seed(0)
CK = sys.argv[1] if len(sys.argv) > 1 else C + "e53_sigreg_100000_seed0.pt"; RES = int(sys.argv[2]) if len(sys.argv) > 2 else 64
TAG = "" if len(sys.argv) == 1 else "_" + CK.split("/")[-1].replace("_seed0.pt", "")
wm = WorldModel(device="cpu", D=192, head="bn", head_hidden=2048, res=RES, pool=4 if RES != 64 else None)
sd = torch.load(CK, map_location="cpu"); wm.enc.load_state_dict(sd["enc"]); wm.pred.load_state_dict(sd["pred"])
W = PushTWorld(seed=0, res=RES); draw = lambda st: np.round(W.render(np.asarray(st).reshape(-1, 7)) * 255).astype(np.uint8)
wm.train_mode(False)
T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)
enc = lambda f: torch.cat([wm.enc(T(f[i:i + 512]) / (255.0 if f.dtype == np.uint8 else 1.0)) for i in range(0, len(f), 512)])

with torch.no_grad():
    # ---------- probe ----------
    d = dict(np.load(C + "explore_s0.npz")); rng = np.random.default_rng(0)
    F, Sst = d["frames"].reshape(-1, *d["frames"].shape[2:]), d["states"].reshape(-1, 7)
    i = rng.choice(len(F), 2000 if RES != 64 else 20000, replace=False)
    F = draw(Sst[i]) if RES != 64 else F[i]; Sst = Sst[i]; i = np.arange(len(F))
    tg = lambda s: np.stack([np.cos(s[:, 6]), np.sin(s[:, 6]), s[:, 4], s[:, 5], s[:, 0], s[:, 1]], 1)
    sy = StandardScaler().fit(tg(Sst[i]))
    pr = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 256), early_stopping=True, max_iter=500,
                                                      random_state=0)).fit(enc(F[i]).numpy(), sy.transform(tg(Sst[i])))
    Tpos = lambda z: sy.inverse_transform(pr.predict(z))[:, 2:4]

    # ---------- part A ----------
    e = explore(PushTWorld(seed=777), 150, length=27, seed=777)
    Fe, Se, Ae = e["frames"], e["states"], T(e["actions"] / MOVE_SCALE)
    if RES != 64:
        Fe = draw(Se).reshape(*Se.shape[:2], 3, RES, RES)
    z0, z1 = enc(Fe[:, 0]), enc(Fe[:, 1])
    roll = wm.rollout(z0, z1, Ae[:, :26]).numpy()                                   # (150, 25, D): z^_2 .. z^_26
    A = {}
    for k in [1, 2, 5, 10, 15, 20, 25]:
        true = Se[:, 1 + k, 4:6]
        im = np.median(np.linalg.norm(Tpos(roll[:, k - 1]) - true, axis=1))
        fl = np.median(np.linalg.norm(Tpos(enc(Fe[:, 1 + k]).numpy()) - true, axis=1))
        cp = np.median(np.linalg.norm(Tpos(z1.numpy()) - true, axis=1))
        A[k] = dict(imagined=float(im), floor=float(fl), copy=float(cp))
        print(f"RES A k {k:2d}: T error imagined {im:5.1f} u | floor (real frame) {fl:5.1f} | copy (nothing moves) {cp:5.1f}", flush=True)

    # ---------- part B ----------
    tasks = dict(np.load(C + "eval_tasks.npz")); w = PushTWorld(seed=0, res=RES); B = {5: [], 10: [], 25: []}
    def rank(x):
        r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r
    for k in range(20):
        acts = np.clip(rng.standard_normal((300, 25, 2)), -1, 1)
        ends = {h: np.empty((300, 7)) for h in B}
        for j, seq in enumerate(acts):
            space, pusher, tee = _space(); _set(pusher, tee, tasks["start"][k])
            for m, a in enumerate(seq):
                _ticks(space, pusher, w.target(np.array(pusher.position), a * MOVE_SCALE), TICKS)
                if m + 1 in ends:
                    ends[m + 1][j] = _get(pusher, tee)
        if TAG == "":
            zg = enc(tasks["goal_frame"][k:k + 1])
            zp, zn = enc(tasks["start_frames"][k, -2:-1]), enc(tasks["start_frames"][k, -1:])
            ap = T(tasks["prev_moves"][k, -1:] / MOVE_SCALE)
        else:   # item 30 (any size, same for 64 and 224): goal and start redrawn from states; history = start frame, move 0
            zg = enc(draw(tasks["goal"][k])); zn = enc(draw(tasks["start"][k])); zp = zn; ap = torch.zeros(1, 2)
        im = wm.rollout(zp.repeat(300, 1), zn.repeat(300, 1), torch.cat([ap.repeat(300, 1)[:, None], T(acts)], 1))
        for h in B:
            ci = ((im[:, h - 1] - zg) ** 2).sum(1).numpy()
            cs = ((enc(w.render(ends[h])) - zg) ** 2).sum(1).numpy()
            B[h].append(float(np.corrcoef(rank(ci), rank(cs))[0, 1]))
    for h in B:
        print(f"RES B H {h:2d}: rank rho (imagined cost vs true-future cost), median over 20 tasks {np.median(B[h]):+.2f} "
              f"(25-75%: {np.percentile(B[h], 25):+.2f} .. {np.percentile(B[h], 75):+.2f})", flush=True)
json.dump(dict(A=A, B=B, ckpt=CK, res=RES), open(f"out/e53_horizon{TAG}.json", "w"), indent=1)
