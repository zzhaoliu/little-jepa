import numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.models.predictors import OraclePredictor

@torch.no_grad()
def cem(z_now, z_goal, pred, low, high, H=10, S=300, E=30, iters=5, init_std=1.0, cost_dims=slice(None), cost_mode='sum'):
    N = len(z_now); mu = torch.zeros(N, H, 2); std = init_std * torch.ones(N, H, 2)
    for _ in range(iters):
        acts = torch.max(torch.min(mu[:, None] + std[:, None] * torch.randn(N, S, H, 2), high), low)
        z = z_now.repeat_interleave(S, 0); g = z_goal.repeat_interleave(S, 0); cost = torch.zeros(N * S)
        for h in range(H):
            z = pred(z, acts[:, :, h].reshape(N * S, 2))
            c = ((z[:, cost_dims] - g[:, cost_dims]) ** 2).sum(1)
            cost = cost + c if cost_mode == 'sum' else c
        best = cost.view(N, S).topk(E, 1, largest=False).indices
        el = torch.gather(acts, 1, best[:, :, None, None].expand(-1, -1, H, 2))
        mu, std = el.mean(1), el.std(1).clamp(min=0.05)
    return torch.max(torch.min(mu[:, 0], high), low)

def run(name, **kw):
    torch.manual_seed(0); w = PointMassWorld(seed=7); N = 20; w.reset(N)
    goal = w.sample_states(N); goal[:, 2:] = 0
    pred = OraclePredictor(w); low, high = torch.from_numpy(w.action_low), torch.from_numpy(w.action_high)
    for _ in range(40):
        w.respond(cem(torch.from_numpy(w.true_state()), torch.from_numpy(goal), pred, low, high, **kw).numpy())
    s = w.true_state(); d = np.linalg.norm(s[:, :2] - goal[:, :2], axis=1); miss = d >= 0.05
    at_wall = ((s[:, :2] <= 0) | (s[:, :2] >= 1)).any(1)
    print(f'{name:34s} reached {int((~miss).sum()):2d}/20   misses pinned at a wall: {int((miss & at_wall).sum())}')

run('more search: S=1000, 10 iters', S=1000, E=100, iters=10)
run('std 0.5 + position-only cost', init_std=0.5, cost_dims=slice(0, 2))
run('all three together', init_std=0.5, cost_dims=slice(0, 2), S=1000, E=100, iters=10)
