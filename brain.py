"""Brain parts: encoder, predictor, sigreg, planner (+ oracle predictor for diagnosis).

Contract: CONTRACTS.md, section "Brain". torch float32 only, batch-first (convention 8:
numpy never enters here; the Agent converts at its door).
The parts don't know about each other; the Agent wires them together.
"""
import torch


class Encoder(torch.nn.Module):
    """observation -> z.   frames (N, 2, res, res) + prev_push (N, 2) -> z (N, D).

    Start: an MLP on the flattened frames with prev_push appended (what the λ sweep used).
    """

    def __init__(self, res=32, D=16, hidden=256):
        super().__init__()
        raise NotImplementedError

    def forward(self, frames, prev_push):
        raise NotImplementedError


class Predictor(torch.nn.Module):
    """(z, push) -> z_next.   z (N, D), push (N, 2) -> z_next (N, D). Never sees frames."""

    def __init__(self, D=16, action_dim=2, hidden=128):
        super().__init__()
        raise NotImplementedError

    def forward(self, z, push):
        raise NotImplementedError


def sigreg(z, dirs):
    """z (N, D), dirs (D, M) random unit directions -> scalar, 0 when z looks like an
    isotropic Gaussian. May simply reuse my_sigreg.py."""
    raise NotImplementedError


class CEM:
    """Planner. Settings fixed at creation; the call carries only what changes each step.

    __call__(z_now (N, D), z_goal (N, D), predictor, action_low (2,), action_high (2,))
      -> first action (N, 2), inside the box.   Runs under torch.no_grad.
    Imagines `horizon` pushes, keeps the best `n_elites` of `n_samples`, refits, repeats
    `n_iters` times. Returns only the FIRST push (MPC: the agent replans every step).
    """

    def __init__(self, horizon=10, n_samples=300, n_elites=30, n_iters=5):
        raise NotImplementedError

    def __call__(self, z_now, z_goal, predictor, action_low, action_high):
        raise NotImplementedError


class OraclePredictor:
    """Story 3 diagnostic. Looks like a predictor, but "z" is the TRUE state (N, 4) and the
    next z comes from the real physics: world.step held ticks_per_act times.
    Converts torch -> numpy -> torch inside (the one place the brain touches the world)."""

    def __init__(self, world):
        raise NotImplementedError

    def __call__(self, z, push):
        raise NotImplementedError
