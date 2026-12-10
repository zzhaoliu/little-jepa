"""E53 item 32, step 0 (2026-12-10, the learner: "is our training code also bad, like the planner was?"). Swap the learned
latent for the TRUTH: train our HistPredictor (the MLP used in E53: inputs x_{t-1}, x_t, a_{t-1}, a_t -> x_t + correction;
Linear (2D+4) -> 256, LayerNorm, SiLU, Linear 256 -> 256, LayerNorm, SiLU, Linear 256 -> D) on the true state instead of the
encoder's latent, with our own data loader `windows()` (the same windows and move alignment as E53) and our move scaling
(move / 100). x = the state as 8 numbers (pusher x, y, vx, vy, T x, y, cos angle, sin angle), each standardised with the
training data's mean and std. Adam 3e-4, batch 128, 5,000 steps, seed 0, CPU.
Readout on held_s777 (400 held-out episodes): median squared error of the prediction (standardised units) with the real
moves, zero moves, shuffled moves, and "copy x_t"; median error of the predicted next pusher and T position in u.
Rule (set before): uses the moves if real < 0.8 x zero. If it does NOT, even on true states, the bug is in our data or
training path: audit before option 1. If it does, the data path and loop can learn moves; the failure is in the latent.
Run: PYTHONPATH=. .venv/bin/python experiments/push_t/e53_truth_predictor.py"""
import numpy as np, torch
from jepa.models.predictors import HistPredictor
from jepa.data.push_t import windows

torch.manual_seed(0); torch.set_num_threads(2)
C = "out/cache/pusht/"
tr, he = dict(np.load(C + "explore_s0.npz")), dict(np.load(C + "held_s777.npz"))
feat = lambda s: np.concatenate([s[..., :6], np.cos(s[..., 6:7]), np.sin(s[..., 6:7])], -1)
mu, sd = feat(tr["states"]).reshape(-1, 8).mean(0), feat(tr["states"]).reshape(-1, 8).std(0)
as_frames = lambda d: dict(frames=(feat(d["states"]) - mu) / sd, actions=d["actions"])   # windows() reads "frames"
P = HistPredictor(D=8, hidden=256); opt = torch.optim.Adam(P.parameters(), lr=3e-4)
it = windows(as_frames(tr), 128, rng=np.random.default_rng(0))
for s in range(1, 5001):
    x, m = (torch.as_tensor(v) for v in next(it)); x = x * 255.0       # windows() divides "frames" by 255: undo
    loss = ((P(x[:, 0], x[:, 1], m[:, 0], m[:, 1]) - x[:, 2]) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if s % 1000 == 0:
        print(f"step {s}: train loss {loss.item():.4f}", flush=True)
x, m = (torch.as_tensor(v) for v in next(windows(as_frames(he), 4000, rng=np.random.default_rng(1)))); x = x * 255.0
with torch.no_grad():
    pr = {k: P(x[:, 0], x[:, 1], a[:, 0], a[:, 1]) for k, a in
          [("real", m), ("zero", torch.zeros_like(m)), ("shuffled", m[torch.randperm(len(m))])]}
err = {k: ((v - x[:, 2]) ** 2).sum(1).median().item() for k, v in pr.items()}
err["copy"] = ((x[:, 1] - x[:, 2]) ** 2).sum(1).median().item()
u = lambda v, i: np.linalg.norm((v[:, i:i + 2] - x[:, 2, i:i + 2]).numpy() * sd[i:i + 2], axis=1)
print(f"RES truth predictor: squared error median | real {err['real']:.3f} | zero {err['zero']:.3f} | shuffled "
      f"{err['shuffled']:.3f} | copy {err['copy']:.3f}", flush=True)
for k in ("real", "zero"):
    print(f"RES {k:4s} moves: next pusher position error median {np.median(u(pr[k], 0)):.1f} u | next T position "
          f"{np.median(u(pr[k], 4)):.1f} u", flush=True)
print(f"RES copy x_t: pusher {np.median(u(x[:, 1], 0)):.1f} u | T {np.median(u(x[:, 1], 4)):.1f} u", flush=True)
print("RES verdict:", "USES the moves" if err["real"] < 0.8 * err["zero"] else "IGNORES the moves", flush=True)
