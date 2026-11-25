"""Push-T bring-up baseline: does the training setup work, before any experiment? (seed 0)
Model: jepa/models/world_model.py (single-frame encoder width 16, D 16; history-2 residual predictor; GroupNorm +
SiLU; lam 1; Adam 3e-4; clip 1; full precision; batch 256 windows = 768 latents per SIGReg).
Checks:
  1. overfit one fixed batch of 32 windows (300 steps): the prediction error must fall far;
  2. a short run (STEPS steps), every EVERY steps: held-out e_1 and e_10, dead conv units, gradient
     sizes and how often clipping fires, SIGReg vs its noise floor;
  3. at the end, on held-out frames: latent_shape (dimensions used; SIGReg / floor), sensitivity to
     the frames (z change when frames are shuffled), state_probe (linear and MLP R^2).
Run: PYTHONPATH=. python experiments/push_t/pusht_bringup.py [STEPS] -> out/pusht_bringup.txt/.json/.png"""
import sys, json, time, numpy as np, torch
from jepa.models.world_model import WorldModel, latent_shape
from jepa.data.push_t import windows, MOVE_SCALE
from jepa.tools.diagnostics import state_probe

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
EVERY = max(STEPS // 12, 1)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
lines = []
def say(s):
    print(s, flush=True); lines.append(s)

tr = dict(np.load("out/cache/pusht/explore_s0.npz")); he = dict(np.load("out/cache/pusht/held_s777.npz"))
T = lambda x: torch.from_numpy(np.asarray(x, np.float32)).to(dev)
hf = T(he["frames"][:200] / 255.0); hm = T(he["actions"][:200] / MOVE_SCALE)          # 200 held-out 11-move trajectories

def zs(d, n, seed):
    rng = np.random.default_rng(seed); E, L1 = d["frames"].shape[:2]
    e, t = rng.integers(E, size=n), rng.integers(L1, size=n)
    with torch.no_grad():
        z = torch.cat([wm.enc(T(d["frames"][e[k:k + 500], t[k:k + 500]] / 255.0)) for k in range(0, n, 500)]).cpu().numpy()
    s = d["states"][e, t]
    return z, np.column_stack([s[:, 0], s[:, 1], s[:, 2], s[:, 3], s[:, 4], s[:, 5], np.cos(s[:, 6]), np.sin(s[:, 6])])

# 1. overfit one batch
torch.manual_seed(0)
wm = WorldModel(device=dev)
f, m = (T(x) for x in next(windows(tr, 32, rng=np.random.default_rng(5))))
first = None
for i in range(300):
    out = wm.step(f, m); first = first or out["mse"]
say(f"1. overfit one batch of 32: prediction mse {first:.4f} -> {out['mse']:.6f} (x{first / max(out['mse'], 1e-12):.0f} lower); sigreg {out['sigreg']:.4f}")

# 2. short run
PROBE_EVERY = int(sys.argv[2]) if len(sys.argv) > 2 else 0          # probe every N checkpoints (0: only at the end)
def probe_angle():
    zt, yt = zs(tr, 4000, 1); zv, yv = zs(he, 1500, 2)
    pr = state_probe(zt, yt, zv, yv, names=["px", "py", "pvx", "pvy", "Tx", "Ty", "cos", "sin"], steps=1500)
    return f"{pr['cos'][1]:.2f}/{pr['sin'][1]:.2f}, T xy {pr['Tx'][1]:.2f}/{pr['Ty'][1]:.2f}, pusher xy {pr['px'][1]:.2f}/{pr['py'][1]:.2f}"
torch.manual_seed(0)
wm = WorldModel(device=dev)
it = windows(tr, 256, rng=np.random.default_rng(0))
log, rows, t0 = [], [], time.time()
floor768 = 0.0013                                                     # SIGReg of a true Gaussian, 768 samples (measured: 0.002 at 512, 0.0005 at 2048)
for s in range(1, STEPS + 1):
    f, m = (T(x) for x in next(it))
    log.append(wm.step(f, m))
    if s % EVERY == 0:
        e1, e10 = wm.k_step_error(hf, hm)
        L = {k: float(np.mean([r[k] for r in log[-EVERY:]])) for k in log[0]}
        dead = wm.dead_units(hf[:, 0])
        rows.append(dict(step=s, e1=e1, e10=e10, dead=dead, **L))
        say(f"step {s:6d} | mse {L['mse']:.5f} | sigreg {L['sigreg']:.4f} ({L['sigreg'] / floor768:.1f}x floor) | spread {L['z_spread']:.2f} | "
            f"grad enc {L['grad_enc']:.3f} pred {L['grad_pred']:.3f} clipped {L['clipped']:.0%} | held e1 {e1:.4f} e10 {e10:.4f} | "
            f"never active {' '.join(f'{d:.0%}' for d in dead)} | {time.time() - t0:.0f}s"
            + (f" | probe T angle (MLP R2, cos/sin) {probe_angle():s}" if PROBE_EVERY and len(rows) % PROBE_EVERY == 0 else ""))

# 3. latent checks
with torch.no_grad():
    zh = wm.encode(hf[:, 1:2]).squeeze(1).cpu().numpy()
    zshuf = wm.encode(hf[torch.randperm(len(hf)), 1:2]).squeeze(1).cpu().numpy()
shape = latent_shape(zh)
say(f"3a. latent shape on held-out frames: uses {shape['participation']:.1f} of 16 dimensions; SIGReg {shape['sigreg_over_floor']:.1f}x a Gaussian's")
say(f"3b. frames matter: z changes by {np.linalg.norm(zshuf - zh, axis=1).mean() / np.linalg.norm(zh.std(0)):.2f} (in units of z's spread) when frames are shuffled")
zt, yt = zs(tr, 6000, 1); zv, yv = zs(he, 2000, 2)
pr = state_probe(zt, yt, zv, yv, names=["pusher x", "pusher y", "pusher vx", "pusher vy", "T x", "T y", "cos a", "sin a"])
say("3c. state probe on held-out (linear / MLP R^2): " + " | ".join(f"{k} {a:.2f}/{b:.2f}" for k, (a, b) in pr.items()))
say("    (pusher velocity is NOT expected from one frame: z_t = E(o_t) sees no motion)")
json.dump(dict(rows=rows, shape=shape, probe=pr), open(f"out/pusht_bringup_{STEPS}.json", "w"))
open(f"out/pusht_bringup_{STEPS}.txt", "w").write("\n".join(lines) + "\n")
torch.save(dict(enc=wm.enc.state_dict(), pred=wm.pred.state_dict()), f"out/cache/pusht/bringup_{STEPS}_seed0.pt")
