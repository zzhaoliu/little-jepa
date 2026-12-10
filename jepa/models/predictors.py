"""Predictors: (z, push) -> next z. torch float32, batch-first. Never see frames.

  two-frame stack (point mass, Two-Room)
    Predictor          MLP, (z, push) -> z_next
    EnsemblePredictor  K Predictors from different starting weights (E24)
    OraclePredictor    diagnostic: "z" is the TRUE state, the next one comes from real physics
  single-frame stack (Push-T)
    HistPredictor      residual, history 2: z^_{t+1} = z_t + MLP(z_{t-1}, z_t, a_{t-1}, a_t)
"""
import torch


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


class HistPredictor(torch.nn.Module):
    """(z_{t-1}, z_t, a_{t-1}, a_t) -> z^_{t+1} = z_t + MLP(...)."""

    def __init__(self, D=16, hidden=256, action_dim=2):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(2 * D + 2 * action_dim, hidden), torch.nn.LayerNorm(hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.LayerNorm(hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, D))

    def forward(self, z_prev, z, a_prev, a):
        return z + self.net(torch.cat([z_prev, z, a_prev, a], 1))


class HistEmbPredictor(torch.nn.Module):
    """E53 item 33 (option 1): HistPredictor with the moves z-scored and embedded, as LeWM feeds its predictor.
    Each move a (2 numbers, in units of MOVE_SCALE) -> z-score with the data's per-dimension mean and std (buffers) -> action
    encoder Linear 2 -> 4 E, SiLU, Linear 4 E -> E (LeWM's Embedder without its 1x1 conv, a 2 -> 2 linear map) -> e(a), E numbers.
    z^_{t+1} = z_t + MLP(cat[z_{t-1}, z_t, e(a_{t-1}), e(a_t)]), MLP = Linear (2 D + 2 E) -> 256, LayerNorm, SiLU,
    Linear 256 -> 256, LayerNorm, SiLU, Linear 256 -> D (as HistPredictor). Same call signature as HistPredictor."""

    def __init__(self, D=16, hidden=256, action_dim=2, emb=None, a_mean=None, a_std=None):
        super().__init__()
        emb = emb or D
        self.register_buffer("a_mean", torch.zeros(action_dim) if a_mean is None else torch.as_tensor(a_mean, dtype=torch.float32))
        self.register_buffer("a_std", torch.ones(action_dim) if a_std is None else torch.as_tensor(a_std, dtype=torch.float32))
        self.act = torch.nn.Sequential(torch.nn.Linear(action_dim, 4 * emb), torch.nn.SiLU(), torch.nn.Linear(4 * emb, emb))
        self.net = torch.nn.Sequential(torch.nn.Linear(2 * D + 2 * emb, hidden), torch.nn.LayerNorm(hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.LayerNorm(hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, D))

    def embed(self, a):
        return self.act((a - self.a_mean) / self.a_std)

    def forward(self, z_prev, z, a_prev, a):
        return z + self.net(torch.cat([z_prev, z, self.embed(a_prev), self.embed(a)], 1))

