"""Why is the T angle missing from the Push-T latent? One-change tests against the bring-up
baseline (jepa/models/world_model.py, lam 1, 50% pokes), 10k steps each, seed 0. Look (no rule): the angle probe.
  lam0.1, lam10   SIGReg weight (more pressure to spread information may pull the angle in)
  poke90          data: 90% of segments are pokes (more T motion, which depends on the angle)
  lewm_latent     LeWM's latent (2026-11-23): D 192, BatchNorm projector (2048) before z, 1024
                  SIGReg directions, lam 0.1
Probe at 5k and 10k: held-out MLP R^2 for pusher xy, T xy, cos/sin angle, and the mean angle
error in degrees (an encoder without the angle: about 90 degrees, the error of guessing).
Run: PYTHONPATH=. python experiments/push_t/pusht_angle.py VARIANT  -> out/pusht_angle_VARIANT.txt"""
import sys, os, time, numpy as np, torch
from jepa.models.world_model import WorldModel, latent_shape
from jepa.worlds.push_t import PushTWorld
from jepa.data.push_t import windows, explore, coverage_report, MOVE_SCALE
from jepa.tools.diagnostics import state_probe

V = sys.argv[1]
STEPS = int(os.environ.get("STEPS_OVERRIDE", {"combo": 20000}.get(V, 10000)))
lam = {"lam0.1": 0.1, "lam10": 10.0, "lewm_latent": 0.1}.get(V, 1.0)
CFG = dict(D=192, head="bn", head_hidden=2048, n_dirs=1024) if V == "lewm_latent" else dict(D=16)
FS = 5 if V in ("fs5", "combo") else 1
CFG["fs"] = FS
dev = "mps" if torch.backends.mps.is_available() else "cpu"
from jepa.data.push_t import explore_turning, windows_fs
def cached(name, make):
    path = f"out/cache/pusht/{name}.npz"
    if not os.path.exists(path):
        t0 = time.time(); np.savez(path, **make()); print(f"collected {name} in {time.time() - t0:.0f}s", flush=True)
    return dict(np.load(path))
if V == "poke90":
    tr = cached("explore_poke90_s0", lambda: explore(PushTWorld(seed=0), 600, length=50, p_poke=0.9, seed=0))
elif V == "turn":
    tr = cached("explore_turn_s0", lambda: explore_turning(PushTWorld(seed=0), 600, length=50, seed=0))
elif V == "data150k":
    tr = cached("explore_150k_s0", lambda: explore(PushTWorld(seed=0), 3000, length=50, seed=0))
elif V == "combo":
    tr = cached("explore_turn_150k_s0", lambda: explore_turning(PushTWorld(seed=0), 3000, length=50, seed=0))
else:
    tr = dict(np.load("out/cache/pusht/explore_s0.npz"))
he = dict(np.load("out/cache/pusht/held_s777.npz"))
lines = []
def say(s): print(s, flush=True); lines.append(s)
say(f"variant {V}: lam {lam}, frameskip {FS}, {STEPS} steps, {CFG}\n" + "\n".join(coverage_report(tr)[0].split("\n")[:3]))
T = lambda x: torch.from_numpy(np.asarray(x, np.float32)).to(dev)
if FS == 1:
    hf, hm = T(he["frames"][:200] / 255.0), T(he["actions"][:200] / MOVE_SCALE)
else:                                        # e_10 = 10 blocks = 50 moves ahead
    from jepa.models.world_model import to_blocks
    hl = cached("held_long_s778", lambda: explore(PushTWorld(seed=778), 200, length=55, seed=778))
    fb, mb = to_blocks(hl["frames"], hl["actions"], FS)
    hf, hm = T(fb / 255.0), T(mb / MOVE_SCALE)

def zs(d, n, seed):
    rng = np.random.default_rng(seed); E, L1 = d["frames"].shape[:2]; e, t = rng.integers(E, size=n), rng.integers(L1, size=n)
    wm.train_mode(False)
    with torch.no_grad():
        z = torch.cat([wm.enc(T(d["frames"][e[k:k + 500], t[k:k + 500]] / 255.0)) for k in range(0, n, 500)]).cpu().numpy()
    s = d["states"][e, t]
    return z, np.column_stack([s[:, 0], s[:, 1], s[:, 4], s[:, 5], np.cos(s[:, 6]), np.sin(s[:, 6])])

def probe():
    ref = dict(np.load("out/cache/pusht/explore_s0.npz"))           # same probe data for every variant
    zt, yt = zs(ref, 6000, 1); zv, yv = zs(he, 2000, 2)
    pr = state_probe(zt, yt, zv, yv, names=["px", "py", "Tx", "Ty", "cos", "sin"], steps=2000)
    # angle error in degrees from an MLP probe of (cos, sin)
    import torch as _t
    _t.manual_seed(0)
    net = _t.nn.Sequential(_t.nn.Linear(zt.shape[1], 256), _t.nn.ReLU(), _t.nn.Linear(256, 256), _t.nn.ReLU(), _t.nn.Linear(256, 2))
    opt = _t.optim.Adam(net.parameters(), 1e-3); X, Y = _t.from_numpy(zt), _t.from_numpy(yt[:, 4:6].astype(np.float32))
    for _ in range(2000):
        k = _t.randint(0, len(X), (256,)); loss = ((net(X[k]) - Y[k]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with _t.no_grad(): p = net(_t.from_numpy(zv)).numpy()
    err = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(p[:, 1], p[:, 0]) - np.arctan2(yv[:, 5], yv[:, 4])))))).mean()
    return " | ".join(f"{k} {v[1]:.2f}" for k, v in pr.items()) + f" | angle error {err:.0f} deg"

torch.manual_seed(0)
wm = WorldModel(lam=lam, device=dev, **CFG)
it = windows(tr, 256, rng=np.random.default_rng(0)) if FS == 1 else windows_fs(tr, 256, fs=FS, rng=np.random.default_rng(0))
log, t0 = [], time.time()
for s in range(1, STEPS + 1):
    f, m = (T(x) for x in next(it)); log.append(wm.step(f, m))
    if s % 5000 == 0 or s == STEPS:
        e1, e10 = wm.k_step_error(hf, hm)
        L = {k: float(np.mean([r[k] for r in log[-1000:]])) for k in log[0]}
        with torch.no_grad(): zh = wm.encode(hf[:, 1:2]).squeeze(1).cpu().numpy()
        sh = latent_shape(zh)
        say(f"step {s}: mse {L['mse']:.5f} sigreg {L['sigreg']:.4f} | e1 {e1:.4f} e10 {e10:.4f} | dims used {sh['participation']:.1f} | "
            f"probe MLP R2: {probe()} | {time.time() - t0:.0f}s")
open(f"out/pusht_angle_{V}.txt", "w").write("\n".join(lines) + "\n")
torch.save(dict(enc=wm.enc.state_dict(), pred=wm.pred.state_dict()), f"out/cache/pusht/angle_{V}_seed0.pt")
# planning evaluation (LeWM protocol), same 50 tasks for every model
import json
from jepa.evaluation.push_t import make_tasks, evaluate
tasks = cached("eval_tasks", lambda: make_tasks(50, seed=4242))
r = evaluate(wm, tasks); json.dump(r, open(f"out/pusht_eval_{V}.json", "w"))
say(f"PLANNING: success {r['success_latched']:.0%} (end {r['success_end']:.0%}), T only {r['t_only_latched']:.0%} | "
    f"final T distance {r['final_T_dist']:.0f} u, angle error {r['final_angle_err']:.0f} deg (medians)")
open(f"out/pusht_angle_{V}.txt", "w").write("\n".join(lines) + "\n")
