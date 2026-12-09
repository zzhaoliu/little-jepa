"""E53 item 15 (2026-12-09, the learner: run C). Does the planner's cost rank states the way the true distance to the goal does?
The planner's cost is c(s, g) = ||E(o_s) - E(o_g)||^2 (jepa/evaluation/push_t.py). True distance:
D(s, g) = max(|(pusher, T position) - goal's| / 20 u, T angle error / 20 deg) (D < 1 = success).
Readout: Spearman rank correlation rho(c, D) over (state, goal) pairs, inside bins of D: [0, 2) near, [2, 5) mid, [5, 15) the
approach (where our planner stalls: E53 item 13, median start 12 -> closest 6). rho = 1: the cost orders states exactly as D.
Also, in [5, 15): rho of c with each part (pusher distance, T distance, angle error) to see what the cost is made of.
  ours: bring-up 30k and E53 100k. States: held_s777 (400 x 12 frames) and our 50 recorded planner runs (item 13), each
        paired with all 50 eval goals (the goal frames the planner uses). 64 px, our renderer.
  LeWM: its 630 recorded planner runs (E51 control set; z of every moment and z_goal saved), each moment paired with its own
        goal and 20 other runs' goals.
Rule (set before): in the approach bin [5, 15), if E53's rho < LeWM's - 0.2, the latent geometry is implicated in the stalled
planning; if within 0.1, it is not (look at the search instead); between: unclear. Limits: different state sets (exploration
vs planner states) for ours and LeWM; one checkpoint each; rank only (not the cost's local slope, which CEM also needs).
Run: PYTHONPATH=. .venv/bin/python experiments/push_t/e53_cost_geometry.py -> out/e53_cost_geometry.json"""
import json
import numpy as np, torch
from jepa.models.world_model import WorldModel
from jepa.worlds.push_t import PushTWorld

C = "out/cache/pusht/"
BINS = [(0, 2), (2, 5), (5, 15)]


def parts(s, g):
    p = np.linalg.norm(s[..., 0:2] - g[..., 0:2], axis=-1); t = np.linalg.norm(s[..., 4:6] - g[..., 4:6], axis=-1)
    a = np.degrees(np.abs(np.angle(np.exp(1j * (s[..., 6] - g[..., 6])))))
    return p, t, a, np.maximum(np.hypot(p, t) / 20, a / 20)


def rank(x):
    r = np.empty(len(x)); r[np.argsort(x, kind="stable")] = np.arange(len(x)); return r


def rho(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1]) if len(a) > 10 else float("nan")


def report(name, c, s, g, gid):
    """gid: which goal each pair belongs to. Pooled rho mixes goals; per-goal rho (median over goals with >= 20 pairs in the
    bin) is what the planner faces: it only compares states for one goal (added after the first run, both reported)."""
    p, t, a, D = parts(s, g); out = {}
    for lo, hi in BINS:
        r = [rho(c[m], D[m]) for k in np.unique(gid) for m in [(gid == k) & (D >= lo) & (D < hi)] if m.sum() >= 20]
        out[f"pergoal_{lo}_{hi}"] = float(np.median(r)) if r else float("nan"); out[f"goals_{lo}_{hi}"] = len(r)
    for lo, hi in BINS:
        m = (D >= lo) & (D < hi); out[f"rho_{lo}_{hi}"] = rho(c[m], D[m]); out[f"n_{lo}_{hi}"] = int(m.sum())
    m = (D >= 5) & (D < 15)
    out.update(rho_pusher=rho(c[m], p[m]), rho_T=rho(c[m], t[m]), rho_angle=rho(c[m], a[m]))
    print(f"RES {name:14s} " + " | ".join(f"D {lo}-{hi}: rho {out[f'rho_{lo}_{hi}']:+.2f} (n {out[f'n_{lo}_{hi}']})" for lo, hi in BINS)
          + f" || in 5-15, rho with pusher {out['rho_pusher']:+.2f}, T {out['rho_T']:+.2f}, angle {out['rho_angle']:+.2f}", flush=True)
    print(f"RES {name:14s} per goal (median): " + " | ".join(f"D {lo}-{hi}: rho {out[f'pergoal_{lo}_{hi}']:+.2f} ({out[f'goals_{lo}_{hi}']} goals)"
                                                       for lo, hi in BINS), flush=True)
    return out


res = {}
# ---------- ours ----------
H, O = np.load(C + "held_s777.npz"), np.load("out/e53_viz_ours.npz")
tasks = dict(np.load(C + "eval_tasks.npz")); G = tasks["goal"]                                   # (50, 7)
w = PushTWorld(seed=0)
for name, ck, kw, runs in [("bring-up 30k", "bringup_30000_seed0.pt", {}, "bringup"),
                           ("E53 100k", "e53_sigreg_100000_seed0.pt", dict(D=192, head="bn", head_hidden=2048), "e53_100k")]:
    wm = WorldModel(device="cpu", **kw); sd = torch.load(C + ck, map_location="cpu")
    wm.enc.load_state_dict(sd["enc"]); wm.train_mode(False)
    enc = lambda f: torch.cat([wm.enc(torch.as_tensor(f[i:i + 512], dtype=torch.float32) / (255.0 if f.dtype == np.uint8 else 1.0))
                               for i in range(0, len(f), 512)]).detach().numpy()
    with torch.no_grad():
        zg = enc(tasks["goal_frame"])                                                            # (50, D)
        S = np.concatenate([H["states"].reshape(-1, 7), O[runs].reshape(-1, 7)])                  # 4800 + 2550 states
        z = enc(np.concatenate([H["frames"].reshape(-1, 3, 64, 64), w.render(O[runs].reshape(-1, 7))]))
    c = ((z[:, None] - zg[None]) ** 2).sum(-1)                                                   # (N, 50)
    res[name] = report(name, c.ravel(), np.repeat(S, 50, 0), np.tile(G, (len(S), 1)), np.tile(np.arange(50), len(S)))

# ---------- LeWM ----------
from pathlib import Path
R = [np.load(Path("out/e51_footprints") / f"control_seed{s}_chunk{k}.npz") for s in range(3) for k in range(3)]
z = np.concatenate([r["z"] for r in R]); zg = np.concatenate([r["z_goal"] for r in R])           # (630, 51, 192), (630, 192)
V = np.load("out/e53_viz_lewm.npz"); S, G = V["state"], V["goal"]                               # our state order
ok = ~np.isnan(S[..., 0]) & ~np.isnan(z[..., 0])
rng = np.random.default_rng(0); cs, ss, gs, ids = [], [], [], []
for i in range(len(z)):
    zi, si = z[i][ok[i]], S[i][ok[i]]
    for j in [i] + list(rng.choice(len(z), 20, replace=False)):
        cs.append(((zi - zg[j]) ** 2).sum(-1)); ss.append(si); gs.append(np.repeat(G[j][None], len(si), 0)); ids.append(np.full(len(si), j))
res["LeWM"] = report("LeWM", np.concatenate(cs), np.concatenate(ss), np.concatenate(gs), np.concatenate(ids))
json.dump(res, open("out/e53_cost_geometry.json", "w"), indent=1)
