"""LeWM's planning loop, ported (2026-12-10, E53 item 29). Our own loop (cem.py cem_history + evaluation/push_t.py) got 30%
with perfect physics where this one gets 90% (PUSH-T E53 items 20-21), so new planning work uses this one.

Ported from stable_worldmodel 0.1.1 (MIT License, https://github.com/galilai-group/stable-worldmodel):
`stable_worldmodel/solver/cem.py` CEMSolver.solve (the optimisation loop only, batch of one), and the execution schedule of
`policy.py` (receding horizon = the whole plan: all H x block moves are executed, then replan). Dropped: gymnasium spaces,
logging, callbacks, the actor warm start (LeWM's eval executes the whole plan, so the warm start reuses nothing).
Checked equal to the original (same seed -> identical plan) by experiments/push_t/e53_cem_port_check.py.

The loop, per plan (one task):
  mean = 0, std = var_scale (both (H, A): H blocks, A = 2 x block numbers, in STANDARDISED move units)
  n_steps times: candidates = N(0, 1) * std + mean   (num_samples of them; candidate 0 is set to the mean itself)
                 cost = cost_fn(candidates)          (num_samples,)  lower is better; no clipping anywhere
                 elites = the topk lowest; mean, std = elites.mean, elites.std (unbiased; no floor)
  return mean
Moves: standardised x data std + data mean = env units (fractions of 100 u for Push-T)."""
import torch

LEWM_MOVE_MEAN = (-0.021, 0.013)            # LeWM's expert data (pusht_expert_train), per move: mean and std (E53 item 19)
LEWM_MOVE_STD = (0.209, 0.213)


class LeWMCEM:
    """One planner per episode (as LeWM: its random generator carries over between the plans of one episode)."""

    def __init__(self, horizon=5, action_dim=10, num_samples=300, var_scale=1.0, n_steps=30, topk=30, seed=42, device="cpu"):
        self.H, self.A, self.N, self.var_scale = horizon, action_dim, num_samples, var_scale
        self.n_steps, self.topk, self.device = n_steps, topk, device
        self.gen = torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def plan(self, cost_fn):
        """cost_fn(candidates (N, H, A) standardised) -> costs (N,). -> best mean plan (H, A), standardised units."""
        mean = torch.zeros(self.H, self.A, device=self.device)
        std = self.var_scale * torch.ones(self.H, self.A, device=self.device)
        for _ in range(self.n_steps):
            cand = torch.randn(1, self.N, self.H, self.A, generator=self.gen, device=self.device)[0] * std + mean
            cand[0] = mean
            cost = cost_fn(cand)
            idx = torch.topk(cost, k=self.topk, largest=False).indices
            el = cand[idx]
            mean, std = el.mean(0), el.std(0)
        return mean


def to_moves(plan, block=5, mean=LEWM_MOVE_MEAN, std=LEWM_MOVE_STD):
    """(H, 2 block) standardised -> (H block, 2) moves in env units (x 100 u for Push-T)."""
    m = plan.reshape(-1, 2)
    return m * torch.as_tensor(std, dtype=m.dtype, device=m.device) + torch.as_tensor(mean, dtype=m.dtype, device=m.device)
