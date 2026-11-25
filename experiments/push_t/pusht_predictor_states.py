"""Predictor representability (look): can the bring-up predictor's architecture learn Push-T's
dynamics from TRUE states? Same shape as jepa/wm.HistPredictor (residual MLP, 2 x 256, LayerNorm,
SiLU), but its "latent" is the true state, written as
  x = (pusher x/512, y/512, vx/500, vy/500, T x/512, T y/512, cos a, sin a)
  x^_{t+1} = x_t + MLP(x_{t-1}, x_t, a_{t-1}/100, a_t/100)
Trained on the 30k exploration moves (20k steps, batch 256, Adam 3e-4), scored on the 400 held-out
11-move trajectories: 1-step and chained 10-step errors in world units and degrees, next to the
"T doesn't move" baseline on the moves where the T really moved.
Run: PYTHONPATH=. python experiments/push_t/pusht_predictor_states.py [STEPS] [HIDDEN] -> out/pusht_predictor_states_STEPS_HIDDEN.txt"""
import sys, time, numpy as np, torch
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
HID = int(sys.argv[2]) if len(sys.argv) > 2 else 256
torch.set_num_threads(2); torch.manual_seed(0)
from jepa.models.predictors import HistPredictor

def feat(s):
    return np.stack([s[..., 0] / 512, s[..., 1] / 512, s[..., 2] / 500, s[..., 3] / 500, s[..., 4] / 512, s[..., 5] / 512,
                     np.cos(s[..., 6]), np.sin(s[..., 6])], -1).astype(np.float32)

tr = dict(np.load("out/cache/pusht/explore_s0.npz")); he = dict(np.load("out/cache/pusht/held_s777.npz"))
X, A = feat(tr["states"]), (tr["actions"] / 100).astype(np.float32)          # (E, 51, 8), (E, 50, 2)
pred = HistPredictor(D=8, hidden=HID)
opt = torch.optim.Adam(pred.parameters(), 3e-4)
rng = np.random.default_rng(0); E, L = A.shape[:2]; t0 = time.time()
for step in range(STEPS):
    e, t = rng.integers(E, size=256), rng.integers(1, L, size=256)           # t: needs t-1 and t+1
    xp, x, xn = (torch.from_numpy(X[e, t + d]) for d in (-1, 0, 1))
    ap, a = torch.from_numpy(A[e, t - 1]), torch.from_numpy(A[e, t])
    loss = ((pred(xp, x, ap, a) - xn) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % (STEPS // 4) == 0:
        print(f"step {step} loss {loss.item():.6f} ({time.time() - t0:.0f}s)", flush=True)

Xh, Ah = torch.from_numpy(feat(he["states"])), torch.from_numpy((he["actions"] / 100).astype(np.float32))   # (400, 12, 8), (400, 11, 2)
with torch.no_grad():
    xp, x, out = Xh[:, 0], Xh[:, 1], []
    for k in range(1, 11):
        xp, x = x, pred(xp, x, Ah[:, k - 1], Ah[:, k]); out.append(x)
    R = torch.stack(out, 1).numpy()                                           # predictions of states 2..11
true = feat(he["states"])[:, 2:12]
def errs(p, q):
    pp = np.linalg.norm((p[..., 0:2] - q[..., 0:2]) * 512, axis=-1)
    tp = np.linalg.norm((p[..., 4:6] - q[..., 4:6]) * 512, axis=-1)
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(p[..., 7], p[..., 6]) - np.arctan2(q[..., 7], q[..., 6]))))))
    return pp, tp, ang
pp, tp, ang = errs(R, true)
S = he["states"]
moved1 = np.linalg.norm(S[:, 2, 4:6] - S[:, 1, 4:6], axis=1) > 0.5
nochange_tp1 = np.linalg.norm(S[:, 2, 4:6] - S[:, 1, 4:6], axis=1)
nochange_tp10 = np.linalg.norm(S[:, 11, 4:6] - S[:, 1, 4:6], axis=1)
nochange_ang10 = np.degrees(np.abs(np.angle(np.exp(1j * (S[:, 11, 6] - S[:, 1, 6])))))
moved10 = nochange_tp10 > 0.5
lines = [f"predictor on true states, held-out 400 trajectories ({STEPS} steps, hidden {HID}, {time.time() - t0:.0f}s)",
         f"1 step:  pusher position error {pp[:, 0].mean():.1f} u | T position error {tp[:, 0].mean():.2f} u "
         f"(moves where the T moved: {tp[moved1, 0].mean():.2f} u vs 'T stays' {nochange_tp1[moved1].mean():.2f} u) | T angle {ang[:, 0].mean():.2f} deg",
         f"10 steps: pusher position error {pp[:, 9].mean():.1f} u | T position error {tp[:, 9].mean():.1f} u "
         f"(trajectories where the T moved: {tp[moved10, 9].mean():.1f} u vs 'T stays' {nochange_tp10[moved10].mean():.1f} u) | "
         f"T angle {ang[:, 9].mean():.1f} deg (T stays: {nochange_ang10[moved10].mean():.1f} deg)",
         f"(for scale: the success test is 20 u and 20 degrees; one pixel of the 64x64 view = 8 u)"]
print("\n".join(lines)); open(f"out/pusht_predictor_states_{STEPS}_{HID}.txt", "w").write("\n".join(lines) + "\n")
