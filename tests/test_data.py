"""Shape checks for data.py. Run: python -m pytest test_data.py -q"""
import numpy as np
from jepa.worlds.point_mass import PointMassWorld
from jepa.data.random_walks import data_maker, cut_observations, batches

W = PointMassWorld()
N, R = 5, W.res


def check(x, shape):
    assert isinstance(x, np.ndarray), f"expected numpy, got {type(x)}"
    assert x.shape == shape, f"expected shape {shape}, got {x.shape}"
    assert x.dtype == np.float32, f"expected float32, got {x.dtype}"


def test_data_maker():
    frames, pushes, states = data_maker(W, N)
    check(frames, (N, 3, R, R))
    check(pushes, (N, 2, 2))
    check(states, (N, 3, 4))


def test_data_maker_frames_match_states():
    """Each stored frame must be the picture of the stored state at that moment."""
    frames, pushes, states = data_maker(W, N)
    for t in range(3):
        assert np.allclose(frames[:, t], W.render(states[:, t]))


def test_cut_observations():
    frames, pushes, states = data_maker(W, N)
    (now_f, now_a), (next_f, next_a), push = cut_observations(frames, pushes)
    check(now_f, (N, 2, R, R)); check(now_a, (N, 2))
    check(next_f, (N, 2, R, R)); check(next_a, (N, 2))
    check(push, (N, 2))


def test_cut_overlap():
    """Convention 7: obs_now's last frame IS obs_next's first frame; the push links them."""
    frames, pushes, states = data_maker(W, N)
    (now_f, now_a), (next_f, next_a), push = cut_observations(frames, pushes)
    assert np.array_equal(now_f[:, -1], next_f[:, 0])
    assert np.array_equal(next_a, push)


def test_batches():
    frames, pushes, states = data_maker(W, N)
    f, p = next(batches(frames, pushes, batch_size=2))
    check(f, (2, 3, R, R)); check(p, (2, 2, 2))


def test_data_maker_longer_records():
    """n_pushes = 3 -> 4 frames, 3 pushes: room for a 2-step chain (E23)."""
    frames, pushes, states = data_maker(W, N, n_pushes=3)
    check(frames, (N, 4, R, R)); check(pushes, (N, 3, 2)); check(states, (N, 4, 4))
