"""Brain parts: encoder, predictor, sigreg, planner (+ oracle predictor for diagnosis).

Contract: docs/CONTRACTS.md, section "Brain". torch float32 only, batch-first (convention 8:
numpy never enters here; the Agent converts at its door).
The parts don't know about each other; the Agent wires them together.
"""
import numpy as np
import torch
from jepa.my_sigreg import sigreg as _my_sigreg


class Encoder(torch.nn.Module):
    """observation -> z.   frames (N, 2, res, res) + prev_push (N, 2) -> z (N, D).

    Start: an MLP on the flattened frames with prev_push appended (what the λ sweep used).
    """

    def __init__(self, res=32, D=16, hidden=256):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(2 * res * res + 2, hidden), torch.nn.ReLU(),   # 2 frames + push in
            torch.nn.Linear(hidden, D))                                    # z out

    def forward(self, frames, prev_push):
        return self.net(torch.cat([frames.flatten(1), prev_push], dim=1))  # (N, 2*res*res + 2) -> (N, D)


class CNNEncoder(torch.nn.Module):
    """observation -> z, for image worlds (Push-T, 2026-11-22).
    frames (N, 2, C, H, W) [before, now] + prev_push (N, 2) -> z (N, D).

    The two frames are stacked along the channels (2C in). Four convolutions, each halving the
    image (kernel 4, stride 2): 64 -> 32 -> 16 -> 8 -> 4, with `width` x (1, 2, 4, 8) channels
    (the shape DreamerV3 uses for 64x64; width is a knob, to be searched with learning curves).
    Then flatten, append the push, and an MLP to z. A convolution uses the same small filter
    everywhere: a shape looks the same wherever it is, which an MLP must learn per position."""

    def __init__(self, C=3, D=16, width=32, hidden=256, action_dim=2, res=64):
        super().__init__()
        layers, c_in = [], 2 * C
        for k in (1, 2, 4, 8):
            layers += [torch.nn.Conv2d(c_in, width * k, 4, stride=2, padding=1), torch.nn.ReLU()]
            c_in = width * k
        self.conv = torch.nn.Sequential(*layers)
        flat = c_in * (res // 16) ** 2
        self.head = torch.nn.Sequential(torch.nn.Linear(flat + action_dim, hidden), torch.nn.ReLU(),
                                        torch.nn.Linear(hidden, D))

    def forward(self, frames, prev_push):
        x = frames.flatten(1, 2)                                            # (N, 2C, H, W)
        return self.head(torch.cat([self.conv(x).flatten(1), prev_push], dim=1))


class Predictor(torch.nn.Module):
    """(z, push) -> z_next.   z (N, D), push (N, 2) -> z_next (N, D). Never sees frames."""

    def __init__(self, D=16, action_dim=2, hidden=128):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(D + action_dim, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, D))

    def forward(self, z, push):
        return self.net(torch.cat([z, push], dim=1))                       # (N, D + 2) -> (N, D)


class EnsemblePredictor(torch.nn.Module):
    """K predictors, each from different random starting weights (E24). Where they disagree,
    the imagination is unsure; a planner can penalize plans that go there.
    z (N, D) -> every member predicts from the same z;  z (K, N, D) -> member k continues its
    OWN imagination z[k]. push (N, 2). Output always (K, N, D).
    Works unchanged in Agent.train (MSE broadcasts over members = their average) and in CEM
    (the cost must then take (K, M, D) and return (M,))."""

    def __init__(self, K=5, D=16, action_dim=2, hidden=128):
        super().__init__()
        self.members = torch.nn.ModuleList(Predictor(D, action_dim, hidden) for _ in range(K))

    def forward(self, z, push):
        if z.dim() == 2:
            return torch.stack([m(z, push) for m in self.members])
        return torch.stack([m(zk, push) for m, zk in zip(self.members, z)])


def sigreg(z, dirs):
    """z (N, D), dirs (D, M) random unit directions -> scalar, 0 when z looks like an
    isotropic Gaussian. May simply reuse my_sigreg.py."""
    return _my_sigreg(z, dirs.to(z.device))                     # my own Epps-Pulley version


class CEM:
    """Planner. Settings fixed at creation; the call carries only what changes each step.

    __call__(z_now (N, D), z_goal (N, D), predictor, action_low (2,), action_high (2,))
      -> first action (N, 2), inside the box.   Runs under torch.no_grad.
    Imagines `horizon` pushes, keeps the best `n_elites` of `n_samples`, refits, repeats
    `n_iters` times. Returns only the FIRST push (MPC: the agent replans every step).
    last_plan: the full final plan (N, horizon, 2) of the latest call, for inspection only.
    """

    def __init__(self, horizon=10, n_samples=300, n_elites=30, n_iters=5, init_std=0.5, min_std=0.05, cost=None):
        """cost: a term from jepa/cost.py, or any cost(z, z_goal) -> (M,) per imagined step.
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


class OraclePredictor:
    """Story 3 diagnostic. Looks like a predictor, but "z" is the TRUE state (N, 4) and the
    next z comes from the real physics: world.step held ticks_per_act times.
    Converts torch -> numpy -> torch inside (the one place the brain touches the world)."""

    def __init__(self, world):
        self.world = world

    def __call__(self, z, push):
        state, a = z.cpu().numpy(), push.cpu().numpy()          # brain -> world (the one exception)
        for _ in range(self.world.ticks_per_act):               # one push = k real ticks
            state = self.world.step(state, a)
        return torch.from_numpy(state).to(z.device)             # world -> brain
