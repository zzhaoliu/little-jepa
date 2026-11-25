"""Shape checks for agent.py. Run: python -m pytest test_agent.py -q"""
import numpy as np
import torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.data.random_walks import data_maker, batches
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent, to_brain, to_world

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


def test_observe_then_plan():
    agent = make_agent()
    agent.reset(N)
    agent.receive_goal(W.render(W.sample_states(N)))
    agent.observe(W.reset(N))
    d, arrived = agent.judge_distance(), agent.arrived()
    assert isinstance(d, np.ndarray) and d.shape == (N,)
    assert arrived.dtype == bool and arrived.shape == (N,)
    a = agent.plan()
    assert isinstance(a, np.ndarray) and a.shape == (N, 2) and a.dtype == np.float32
    assert (W.action_low <= a).all() and (a <= W.action_high).all(), "action outside the box"


def test_arrived_dots_stop_pushing():
    agent = make_agent()
    agent.reset(N)
    frames = W.reset(N)
    agent.receive_goal(frames[:, 1])                 # goal = where it already is, still
    agent.observe(frames)
    assert agent.arrived().all(), "same picture as goal must count as arrived"
    assert (agent.plan() == 0).all()


def test_act_remembers_push():
    """The push plan() returns must be the one it pairs with the next frames."""
    agent = make_agent()
    agent.reset(N)
    agent.receive_goal(W.render(W.sample_states(N)))
    agent.observe(W.reset(N))
    a = agent.plan()
    assert np.allclose(to_world(agent.last_push), a)


def test_reset_zeros_push():
    agent = make_agent()
    agent.reset(N)
    agent.receive_goal(W.render(W.sample_states(N)))
    agent.observe(W.reset(N))
    agent.plan()
    agent.reset(N)
    assert (to_world(agent.last_push) == 0).all(), "reset must forget the old push"


def test_train():
    agent = make_agent()
    frames, pushes, states = data_maker(W, 64)
    log = agent.train(batches(frames, pushes, batch_size=16), steps=3)
    for key in ("loss", "mse", "sigreg", "z_spread"):
        assert key in log and len(log[key]) == 3, f"log must have 3 values of {key}"


def test_goal_forgotten_after_train_and_reset():
    """A z_goal from an older encoder would be stale: it must be forgotten, loudly."""
    agent = make_agent()
    agent.reset(N); agent.receive_goal(W.render(W.sample_states(N)))
    frames, pushes, states = data_maker(W, 64)
    agent.train(batches(frames, pushes, batch_size=16), steps=3, verbose=False)
    assert agent._z_goal is None
    agent.receive_goal(W.render(W.sample_states(N))); agent.observe(W.reset(N)); agent.reset(N)
    assert agent._z_goal is None and agent._z_now is None


def test_train_chain_runs():
    """Records of 4 frames: train() uses a 2-step chain and still logs every step."""
    from jepa.data.random_walks import data_maker, batches
    from jepa.worlds.point_mass import PointMassWorld
    from jepa.models.encoders import Encoder
    from jepa.models.predictors import Predictor
    from jepa.planning.cem import CEM
    from jepa.agent import Agent
    w = PointMassWorld()
    f, p, _ = data_maker(w, 64, n_pushes=3)
    a = Agent(Encoder(w.res, 16), Predictor(16), CEM(), w.action_low, w.action_high)
    log = a.train(batches(f, p, batch_size=16), steps=3, verbose=False)
    assert len(log["mse"]) == 3
