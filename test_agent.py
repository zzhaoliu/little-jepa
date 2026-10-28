"""Shape checks for agent.py. Run: python -m pytest test_agent.py -q"""
import numpy as np
import torch
from world import PointMassWorld
from data import data_maker, batches
from brain import Encoder, Predictor, CEM
from agent import Agent, to_brain, to_world

W = PointMassWorld()
N, R, D = 3, W.res, 16


def make_agent():
    return Agent(Encoder(R, D), Predictor(D), CEM(horizon=3, n_samples=20, n_elites=5, n_iters=2),
                 W.action_low, W.action_high)


def test_boundary():
    x = np.zeros((N, 2), dtype=np.float32)
    t = to_brain(x, "cpu")
    assert isinstance(t, torch.Tensor) and t.dtype == torch.float32
    back = to_world(t)
    assert isinstance(back, np.ndarray) and back.dtype == np.float32 and back.shape == (N, 2)


def test_act():
    agent = make_agent()
    frames = W.reset(N)
    agent.reset(N)
    a = agent.act(frames, W.render(W.sample_states(N)))
    assert isinstance(a, np.ndarray) and a.shape == (N, 2) and a.dtype == np.float32
    assert (W.action_low <= a).all() and (a <= W.action_high).all(), "action outside the box"
    d = agent.goal_distance()
    assert isinstance(d, np.ndarray) and d.shape == (N,)


def test_act_remembers_push():
    """The push act() returns must be the one it pairs with the next frames."""
    agent = make_agent()
    agent.reset(N)
    a = agent.act(W.reset(N), W.render(W.sample_states(N)))
    assert np.allclose(to_world(agent.last_push), a)


def test_reset_zeros_push():
    agent = make_agent()
    agent.reset(N)
    agent.act(W.reset(N), W.render(W.sample_states(N)))
    agent.reset(N)
    assert (to_world(agent.last_push) == 0).all(), "reset must forget the old push"


def test_train():
    agent = make_agent()
    frames, pushes, states = data_maker(W, 64)
    log = agent.train(batches(frames, pushes, batch_size=16), steps=3)
    for key in ("loss", "mse", "sigreg", "z_spread"):
        assert key in log and len(log[key]) == 3, f"log must have 3 values of {key}"
