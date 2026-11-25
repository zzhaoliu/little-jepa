"""jepa/worlds/push_t.py: the world reproduces gym-pusht, and its own helpers are consistent."""
import warnings
import numpy as np
import pytest
from jepa.worlds.push_t import PushTWorld, dino_wm_success, coverage, tee_polygons, SCALE, LENGTH, RADIUS, SIZE

gym = pytest.importorskip("gymnasium")
pytest.importorskip("gym_pusht")


def gym_env():
    warnings.filterwarnings("ignore")
    return gym.make("gym_pusht/PushT-v0", obs_type="state").unwrapped


def test_matches_gym_pusht_step_by_step():
    w = PushTWorld(seed=3, relative=False)
    rng = np.random.default_rng(0)
    for k in range(4):
        start5 = np.array([*rng.integers(50, 450, 2), *rng.integers(100, 400, 2), rng.uniform(-np.pi, np.pi)])
        e = gym_env(); e.reset(seed=0, options={"reset_to_state": start5})
        w.reset(1, start=start5[None])
        mine, theirs = w.true_state()[0], np.array([*e.agent.position, *e.agent.velocity, *e.block.position, e.block.angle])
        assert np.allclose(mine, theirs, atol=1e-9)
        for _ in range(60):
            a = rng.uniform(0, 512, 2)
            # aim at the T sometimes, so contact happens
            if rng.random() < 0.5:
                a = theirs[4:6] + rng.normal(0, 40, 2)
            e.step(a); w.respond(a[None])
            mine = w.true_state()[0]
            theirs = np.array([*e.agent.position, *e.agent.velocity, *e.block.position, e.block.angle])
            assert np.allclose(mine, theirs, atol=1e-6), (mine, theirs)


def test_act_from_state_lands_exactly_and_matches_one_action():
    w = PushTWorld(seed=0, relative=False)
    s = w.sample_states(20); s[:, 6] = np.linspace(-3, 3, 20)
    assert np.allclose(w.act(s, s[:, :2], ticks=0), s)         # zero ticks: nothing moves, T not shifted
    w.reset(20, start=s[:, [0, 1, 4, 5, 6]])
    s0 = w.true_state()
    a = s0[:, 4:6] + 30                                      # some contact
    w.respond(a)
    # one action from a fresh space vs the persistent episode: identical without contact; with
    # contact, pymunk's solver caches differ (fresh vs warm), measured 0.28 px: allow 1 px
    d = np.abs(w.act(s0, a) - w.true_state())
    assert d[:, :4].max() < 1e-9 and d[:, 4:6].max() < 1.0 and d[:, 6].max() < 0.02
    assert (d.max(1) < 1e-9).sum() >= 10                     # most rows: no contact, exact


def test_t_stops_when_not_pushed():
    w = PushTWorld(seed=0, relative=False)
    w.reset(1, start=np.array([[100, 300, 256, 300, 0.0]]))
    for _ in range(10):
        w.respond(np.array([[330.0, 300.0]]))                # push into the T
    assert not np.allclose(w.true_state()[0, 4:7], [256, 300, 0])          # it was pushed
    w.respond(np.array([[60.0, 60.0]]))                      # retreat: contact ends in this action
    left = w.true_state()[0, 4:7].copy()
    w.respond(np.array([[60.0, 60.0]]))                      # untouched for a whole action
    assert np.array_equal(w.true_state()[0, 4:7], left)      # not even a coasting drift


def test_rgb_is_a_mix_of_the_masks():
    from jepa.worlds.push_t import WHITE, BLUE, GREY
    s = PushTWorld(seed=0).sample_states(3)
    rgb, m = PushTWorld(seed=0).render(s), PushTWorld(seed=0, colour="masks").render(s)
    fp, ft = m[:, 0], m[:, 1]
    for ch in range(3):
        assert np.allclose(rgb[:, ch], WHITE[ch] * (1 - fp - ft) + BLUE[ch] * fp + GREY[ch] * ft, atol=1e-6)


def test_render_areas_and_position():
    w = PushTWorld(seed=0, res=64, colour="masks")
    s = np.array([[100.0, 400.0, 0, 0, 300.0, 200.0, 0.7]])
    f = w.render(s)[0]
    px = (SIZE / 64) ** 2
    assert abs(f[0].sum() * px - np.pi * RADIUS ** 2) / (np.pi * RADIUS ** 2) < 0.03
    t_area = LENGTH * SCALE * SCALE + SCALE * (LENGTH - 1) * SCALE
    assert abs(f[1].sum() * px - t_area) / t_area < 0.02
    ys, xs = np.mgrid[0:64, 0:64]
    cy, cx = (f[0] * ys).sum() / f[0].sum(), (f[0] * xs).sum() / f[0].sum()
    assert abs((cx + 0.5) * 8 - 100) < 1 and abs((cy + 0.5) * 8 - 400) < 1   # row = y


def test_coverage_matches_gym():
    e = gym_env()
    rng = np.random.default_rng(1)
    for _ in range(5):
        e.reset(seed=0, options={"reset_to_state": [100, 100, *rng.integers(150, 350, 2), rng.uniform(-np.pi, np.pi)]})
        s = np.array([[*e.agent.position, 0, 0, *e.block.position, e.block.angle]])
        assert abs(coverage(s)[0] - e._get_coverage()) < 1e-9


def test_dino_wm_success():
    g = np.array([[100, 100, 0, 0, 300, 300, 0.1]])
    near = g + np.array([[5, 5, 9, 9, 5, 5, 0.3]])            # velocity ignored; angle 0.3 < 0.349
    far = g + np.array([[15, 0, 0, 0, 15, 0, 0]])            # 21.2 px
    turned = g.copy(); turned[0, 6] = 0.1 + 2 * np.pi - 0.3  # wraps to 0.3
    assert dino_wm_success(near, g)[0] and not dino_wm_success(far, g)[0] and dino_wm_success(turned, g)[0]


def test_relative_actions():
    a, r = PushTWorld(seed=0, relative=False), PushTWorld(seed=0)
    s = a.sample_states(5)
    move = np.array([[30.0, -20.0]] * 5)
    assert np.allclose(r.act(s, move), a.act(s, s[:, :2] + move))
    assert np.allclose(r.act(s, move * 10), a.act(s, np.clip(s[:, :2] + np.clip(move * 10, -100, 100), 0, 512)))   # clipped
    edge = s.copy(); edge[:, 0] = 500
    assert (r.act(edge, np.array([[100.0, 0]] * 5), ticks=200)[:, 0] <= 512 + 1e-6).all()   # stays on the table


def test_cnn_encoder_and_windows():
    import torch
    from jepa.models.encoders import CNNEncoder
    from jepa.models.predictors import Predictor
    from jepa.planning.cem import CEM
    from jepa.agent import Agent
    from jepa.data.push_t import explore, windows
    w = PushTWorld(seed=0)
    d = explore(w, 4, length=6, seed=0)
    it = windows(d, 8, P=2)
    f, m = next(it)
    assert f.shape == (8, 3, 3, 64, 64) and f.dtype == np.float32 and 0 <= f.min() and f.max() <= 1
    assert m.shape == (8, 2, 2) and np.abs(m).max() <= 1.0
    enc = CNNEncoder(C=3, D=16, width=8)
    z = enc(torch.from_numpy(f[:, 0:2]), torch.from_numpy(m[:, 0]))
    assert z.shape == (8, 16)
    a = Agent(enc, Predictor(16), CEM(), -np.ones(2, np.float32), np.ones(2, np.float32))
    log = a.train(it, 3, verbose=False)
    assert len(log["loss"]) == 3 and np.isfinite(log["loss"]).all()
