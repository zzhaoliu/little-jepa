"""The Agent: given its parts, wires them together. Speaks numpy outside, torch inside.

Contract: CONTRACTS.md, section "Agent". See STORIES.md, stories 1, 2 and 4.
Convention 8: numpy crosses into torch ONLY in to_brain / to_world, at this door.
"""
import numpy as np
import torch


def to_brain(x, device):
    """numpy -> torch float32 on device. The ONLY way in."""
    raise NotImplementedError


def to_world(x):
    """torch -> numpy float32 on cpu. The ONLY way out."""
    raise NotImplementedError


class Agent:
    """Given an encoder, predictor and planner; any of them can be swapped later
    (e.g. agent.planner = CEM(horizon=20)).

    Remembers ONLY the last push it sent: it is the push between the two frames the
    world will return next, so it completes the next observation (convention 3).
    """

    def __init__(self, encoder, predictor, planner, action_low, action_high,
                 lam=1.0, n_dirs=64, lr=1e-3, device="cpu"):
        """action_low, action_high: numpy (2,), from the world. lam: SIGReg weight (start 1)."""
        raise NotImplementedError

    def reset(self, n=1):
        """New episode for n dots: remembered push = zeros (n, 2) -> "standing still"."""
        raise NotImplementedError

    def act(self, frames, goal_frame):
        """frames (N, 2, res, res), goal_frame (N, res, res), numpy -> action (N, 2) numpy.

        obs  = (frames, remembered push)                    -> encoder -> z_now
        goal = (goal_frame twice, zero push) "there, still" -> encoder -> z_goal
        planner(z_now, z_goal, predictor, box) -> first push; remember it; return it.
        Also stores the latent distance |z_now - z_goal| for goal_distance().
        """
        raise NotImplementedError

    def goal_distance(self):
        """Latent distance computed in the last act(), numpy (N,). Story 2's stop rule
        ("I think I've arrived") uses it. The agent's belief, NOT the true distance."""
        raise NotImplementedError

    def train(self, batches, steps):
        """batches: an iterator of (frames (B, 3, res, res), pushes (B, 2, 2)) numpy records.
        For each: cut_observations -> z_now, z_target (gradient through BOTH, convention 9)
        loss = MSE(predictor(z_now, push), z_target) + lam * sigreg(cat(z_now, z_target), dirs)
        -> log: dict of lists, keys "loss", "mse", "sigreg", "z_spread" (one value per step).
        """
        raise NotImplementedError
