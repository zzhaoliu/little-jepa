"""Experiment (not design): a LEARNED RULER on TRUE states, used by the oracle planner.
Does "pushes needed" fix what Euclidean cost broke (16/20 with full cost)?
Run: PYTHONPATH=. python experiments/point_mass/ruler_true_state.py"""
import numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.models.predictors import OraclePredictor

torch.manual_seed(0)
W, T = PointMassWorld(seed=0), 30

# 1. explore: random walks, recording only what happened (true states here)
start = W.sample_states(3000)
walk = [start]
for _ in range(T):
    s, a = walk[-1], W.sample_actions(len(start))
    for _ in range(W.ticks_per_act):
        s = W.step(s, a)
    walk.append(s)
walk = torch.from_numpy(np.stack(walk, 1))               # (3000, T+1, 4)

# 2. hindsight: any (s_i, s_j), j > i, is a fact "from s_i I reached s_j in j - i pushes".
#    The goal means "there, STILL", so the 'there' side keeps only position, v = 0.
def pairs(n):
    w = torch.randint(0, len(walk), (n,))
    i = torch.randint(0, T, (n,)); j = i + 1 + (torch.rand(n) * (T - i)).long()
    here, there = walk[w, i], walk[w, j].clone(); there[:, 2:] = 0
    return here, there, (j - i).float()

ruler = torch.nn.Sequential(torch.nn.Linear(8, 128), torch.nn.ReLU(),
                            torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 1))
opt = torch.optim.Adam(ruler.parameters(), 1e-3)
for step in range(4000):
    here, there, k = pairs(512)
    loss = ((ruler(torch.cat([here, there], 1)).squeeze(1) - k) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 1000 == 0 or step == 3999:
        print(f"ruler step {step:4d}  mse {loss.item():7.2f}  (label = pushes, 1..{T})")

# 3. plan with the oracle predictor; cost = learned pushes-to-go, summed over the horizon
@torch.no_grad()
def cem(z, goal, pred, low, high, H=10, S=300, E=30, iters=5, cost="ruler"):
    N = len(z); mu = torch.zeros(N, H, 2); std = 0.5 * torch.ones(N, H, 2)
    for _ in range(iters):
        acts = torch.max(torch.min(mu[:, None] + std[:, None] * torch.randn(N, S, H, 2), high), low)
        zz, g, c = z.repeat_interleave(S, 0), goal.repeat_interleave(S, 0), torch.zeros(N * S)
        for h in range(H):
            zz = pred(zz, acts[:, :, h].reshape(N * S, 2))
            c += ruler(torch.cat([zz, g], 1)).squeeze(1) if cost == "ruler" else ((zz - g) ** 2).sum(1)
        best = c.view(N, S).topk(E, 1, largest=False).indices
        el = acts[torch.arange(N)[:, None], best]
        mu, std = el.mean(1), el.std(1).clamp(min=0.05)
    return torch.max(torch.min(mu[:, 0], high), low)

for cost in ["euclid", "ruler"]:
    torch.manual_seed(0); env = PointMassWorld(seed=7); env.reset(20)
    goal = env.sample_states(20); goal[:, 2:] = 0
    pred, lo, hi = OraclePredictor(env), torch.from_numpy(env.action_low), torch.from_numpy(env.action_high)
    for _ in range(40):
        env.respond(cem(torch.from_numpy(env.true_state()), torch.from_numpy(goal), pred, lo, hi, cost=cost).numpy())
    s = env.true_state(); d = np.linalg.norm(s[:, :2] - goal[:, :2], axis=1)
    wall = ((s[:, :2] <= 0) | (s[:, :2] >= 1)).any(1)
    print(f"oracle + {cost:6s} cost: reached {int((d < 0.05).sum()):2d}/20   misses at wall {int(((d >= 0.05) & wall).sum())}   median end distance {np.median(d):.3f}")
