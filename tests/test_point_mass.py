"""Shape checks for world.py. Run: python -m pytest test_world.py -q

Each test fails until its method is written. They check the contract (shape, dtype,
range), not whether the physics is right.
"""
import numpy as np
from jepa.worlds.point_mass import PointMassWorld

W = PointMassWorld()
N, R = 3, W.res


def check(x, shape):
    assert isinstance(x, np.ndarray), f"expected numpy, got {type(x)}"
    assert x.shape == shape, f"expected shape {shape}, got {x.shape}"
    assert x.dtype == np.float32, f"expected float32, got {x.dtype}"


def test_step():
    check(W.step(W.sample_states(N), W.sample_actions(N)), (N, 4))


def test_render():
    f = W.render(W.sample_states(N))
    check(f, (N, R, R))
    assert 0 <= f.min() and f.max() <= 1


def test_sample_states():
    s = W.sample_states(N)
    check(s, (N, 4))
    assert (0 <= s[:, :2]).all() and (s[:, :2] <= 1).all(), "position off the table"


def test_sample_actions():
    a = W.sample_actions(N)
    check(a, (N, 2))
    assert (W.action_low <= a).all() and (a <= W.action_high).all(), "action outside the box"


def test_reset():
    f = W.reset(N)
    check(f, (N, 2, R, R))
    assert np.array_equal(f[:, 0], f[:, 1]), "reset must show the same frame twice"
    assert (W.true_state()[:, 2:] == 0).all(), "reset must start still (v = 0)"


def test_respond():
    W.reset(N)
    f = W.respond(W.sample_actions(N))
    check(f, (N, 2, R, R))


def test_respond_frames_chain():
    """Convention 7's assumption: the 'after' frame of one respond is the 'before' of the next."""
    W.reset(N)
    f1 = W.respond(W.sample_actions(N))
    f2 = W.respond(W.sample_actions(N))
    assert np.array_equal(f1[:, 1], f2[:, 0])


def test_true_state():
    W.reset(N)
    check(W.true_state(), (N, 4))


def test_reset_from_given_start():
    """Fixed evaluation tasks: reset must start exactly where told, and still."""
    start = W.sample_states(N)
    W.reset(N, start=start)
    assert np.allclose(W.true_state()[:, :2], start[:, :2])
    assert (W.true_state()[:, 2:] == 0).all()
