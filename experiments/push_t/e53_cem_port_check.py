"""E53 item 29: is jepa/planning/cem_lewm.py identical to LeWM's CEMSolver? Same cost function (a fixed random quadratic in
the candidates), same seed: both plans must be equal to the last digit, for two consecutive plans (the generator carries over).
Run with the le-wm venv (it has stable_worldmodel): PYTHONPATH=. ~/Projects/le-wm/.venv/bin/python experiments/push_t/e53_cem_port_check.py"""
from types import SimpleNamespace
import numpy as np, torch, gymnasium as gym
from stable_worldmodel.solver.cem import CEMSolver
from jepa.planning.cem_lewm import LeWMCEM

torch.manual_seed(0); W = torch.randn(5, 10); T = torch.randn(5, 10)
cost = lambda c: ((c - T) ** 2 * W.abs()).sum((-1, -2))                  # (N, H, A) -> (N,)


class M(torch.nn.Module):
    def get_cost(self, info, cand):
        return cost(cand[0])[None]


ref = CEMSolver(M(), batch_size=1, num_samples=300, var_scale=1.0, n_steps=30, topk=30, device="cpu", seed=42)
ref.configure(action_space=gym.spaces.Box(-np.inf, np.inf, (1, 2)), n_envs=1, config=SimpleNamespace(horizon=5, action_block=5))
ours = LeWMCEM(seed=42)
for k in range(2):
    a = ref({"state": torch.zeros(1, 1)})["actions"][0]; b = ours.plan(cost)
    print(f"RES plan {k}: identical {torch.equal(a, b)} | max diff {(a - b).abs().max().item():.2e}", flush=True)
