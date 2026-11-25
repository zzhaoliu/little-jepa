"""CEM planners (cross-entropy method, model-predictive). torch, batch-first.

  CEM           two-frame stack (point mass, Two-Room): z_now -> first push; cost summed over
                every imagined step, any cost term from jepa.planning.costs / critics
  cem_history   single-frame stack (Push-T): plans from (z_{t-1}, z_t, a_{t-1}) with a
                WorldModel's rollout, frameskip-aware; cost = ||last z^ - z_goal||^2 (LeWM)
"""
import torch

HORIZON = 25                     # Push-T planning horizon in moves (jepa.evaluation.push_t)


class CEM:
    """Planner. Settings fixed at creation; the call carries only what changes each step.

    __call__(z_now (N, D), z_goal (N, D), predictor, action_low (2,), action_high (2,))
      -> first action (N, 2), inside the box.   Runs under torch.no_grad.
    Imagines `horizon` pushes, keeps the best `n_elites` of `n_samples`, refits, repeats
    `n_iters` times. Returns only the FIRST push (MPC: the agent replans every step).
    last_plan: the full final plan (N, horizon, 2) of the latest call, for inspection only.
    """

    def __init__(self, horizon=10, n_samples=300, n_elites=30, n_iters=5, init_std=0.5, min_std=0.05, cost=None):
        """cost: a term from jepa/planning/costs.py + critics.py, or any cost(z, z_goal) -> (M,) per imagined step.
        If cost.uses_push, it is called as cost(z, z_goal, push). Default: squared latent distance."""
        self.horizon, self.n_samples, self.n_elites = horizon, n_samples, n_elites
        self.n_iters, self.init_std, self.min_std = n_iters, init_std, min_std
        self.cost = cost if cost is not None else (lambda z, g: ((z - g) ** 2).sum(dim=1))

    @torch.no_grad()                                           # planning never calls backward
    def __call__(self, z_now, z_goal, predictor, action_low, action_high):
        N, S, H = len(z_now), self.n_samples, self.horizon
        low, high = action_low.to(z_now.device), action_high.to(z_now.device)
        mu = torch.zeros(N, H, 2, device=z_now.device)        # start: "no preference"
        std = self.init_std * torch.ones(N, H, 2, device=z_now.device)   # 0.5: 1.0 wasted samples on clipped full pushes (oracle 13 -> 16/20)
        for _ in range(self.n_iters):
            # 1. sample S push sequences per dot, kept inside the box   (N, S, H, 2)
            acts = (mu[:, None] + std[:, None] * torch.randn(N, S, H, 2, device=z_now.device))
            acts = torch.max(torch.min(acts, high), low)
            # 2. imagine each sequence with the predictor; cost = distance to goal at EVERY step
            z = z_now.repeat_interleave(S, dim=0)              # (N*S, D)
            goal = z_goal.repeat_interleave(S, dim=0)
            cost = torch.zeros(N * S, device=z_now.device)
            uses_push = getattr(self.cost, "uses_push", False)
            for h in range(H):
                a = acts[:, :, h].reshape(N * S, 2)
                z = predictor(z, a)
                cost += self.cost(z, goal, a) if uses_push else self.cost(z, goal)   # sum over steps: arriving early is cheaper
            # 3. keep the best n_elites, refit the sampling distribution to them
            best = cost.view(N, S).topk(self.n_elites, dim=1, largest=False).indices   # (N, E)
            elites = acts[torch.arange(N)[:, None], best]       # (N, E, H, 2): each dot picks its own rows
            mu, std = elites.mean(dim=1), elites.std(dim=1).clamp(min=self.min_std)  # floor: never 0
        self.last_plan = torch.max(torch.min(mu, high), low)  # inspection only; not used to act
        return self.last_plan[:, 0]                            # MPC: only the FIRST push


@torch.no_grad()
def cem_history(wm, z_prev, z, a_prev, z_goal, samples=300, elites=30, rounds=30, horizon=HORIZON):
    """Batched over N tasks; horizon in MOVES. A frameskip-fs model plans horizon/fs blocks of fs
    moves (2 fs numbers each). -> best mean plan (N, horizon/fs, 2 fs) in [-1, 1]."""
    fs = getattr(wm, "fs", 1)
    N, dev, Hb, A = z.shape[0], z.device, horizon // fs, 2 * fs
    mu = torch.zeros(N, Hb, A, device=dev); sd = torch.ones(N, Hb, A, device=dev)
    rep = lambda x: x.repeat_interleave(samples, 0)
    zp0, z0, ap0, g = rep(z_prev), rep(z), rep(a_prev), rep(z_goal)
    for _ in range(rounds):
        acts = (mu[:, None] + sd[:, None] * torch.randn(N, samples, Hb, A, device=dev)).clamp(-1, 1)
        a = acts.reshape(N * samples, Hb, A)
        roll = wm.rollout(zp0, z0, torch.cat([ap0[:, None], a], 1))     # (N*S, Hb, D)
        cost = ((roll[:, -1] - g) ** 2).sum(1).view(N, samples)
        best = cost.topk(elites, dim=1, largest=False).indices
        el = acts[torch.arange(N)[:, None], best]
        mu, sd = el.mean(1), el.std(1).clamp(min=0.05)
    return mu
