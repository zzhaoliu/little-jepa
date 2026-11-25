"""jepa/tools/diagnostics.py: the rank tests, the fitted trend, the world-model report."""
import numpy as np
from jepa.tools.diagnostics import avg_rank, spearman, affine_r2, trend, WorldModelReport


def test_ties_are_averaged():
    assert list(avg_rank([0, 0, 1])) == [0.5, 0.5, 2.0]


def test_spearman_is_order_only():
    x = np.arange(20.0)
    assert abs(spearman(x, x ** 3 + 7) - 1) < 1e-9          # any rising function: same order
    assert abs(spearman(x, -x) + 1) < 1e-9


def test_affine_r2_ignores_scale_and_shift():
    t = np.random.default_rng(0).normal(size=50)
    assert affine_r2(3 * t + 5, t) > 0.999


def test_trend_smooths_noise_but_keeps_shape():
    steps = np.arange(500, 12001, 500.0)
    clean = 0.004 + 0.02 * np.exp(-steps / 2000)                    # falls, then flat
    noisy = clean * np.exp(np.random.default_rng(0).normal(0, 0.15, len(steps)))   # +-15%, as E42
    t = trend(steps, noisy)
    assert np.abs(np.log(t / clean)).mean() < np.abs(np.log(noisy / clean)).mean() * 0.7   # noise cut (about 45% here)
    assert t[0] > 3 * t[-1]                                         # the fall is kept
    line = 2.0 - steps / 12000                                      # a straight line is fitted exactly
    assert np.allclose(trend(steps, line, log=False), line)


def test_world_model_report_runs():
    import torch
    from jepa.worlds.point_mass import PointMassWorld
    from jepa.data.random_walks import data_maker, batches
    from jepa.models.encoders import Encoder
    from jepa.models.predictors import Predictor
    from jepa.planning.cem import CEM
    from jepa.agent import Agent
    torch.manual_seed(0)
    w = PointMassWorld(seed=0)
    f, p, _ = data_maker(w, 500); hf, hp, _ = data_maker(PointMassWorld(seed=1), 200, n_pushes=11)
    a = Agent(Encoder(w.res, 16), Predictor(16), CEM(), w.action_low, w.action_high)
    rep = WorldModelReport(a, hf, hp, every=10)
    a.train(batches(f, p, batch_size=64), steps=60, verbose=False, on_step=rep.on_step, log=rep.log)
    out = rep.finish()
    assert len(out["rows"]) == 6 and out["K"] == 10
    r = np.array(out["rows"])
    assert (r[:, 5] >= r[:, 3]).all()                               # 10 chained steps err more than 1


def test_early_stopping_keeps_best():
    import torch
    from jepa.worlds.point_mass import PointMassWorld
    from jepa.data.random_walks import data_maker, batches
    from jepa.models.encoders import Encoder
    from jepa.models.predictors import Predictor
    from jepa.planning.cem import CEM
    from jepa.agent import Agent
    torch.manual_seed(0)
    w = PointMassWorld(seed=0)
    f, p, _ = data_maker(w, 300); hf, hp, _ = data_maker(PointMassWorld(seed=1), 100, n_pushes=4)
    a = Agent(Encoder(w.res, 16), Predictor(16), CEM(), w.action_low, w.action_high, lr=3e-2)   # noisy on purpose
    rep = WorldModelReport(a, hf, hp, every=5, patience=2)
    a.train(batches(f, p, batch_size=32), steps=400, verbose=False, on_step=rep.on_step, log=rep.log)
    out = rep.finish()
    r = np.array(out["rows"])
    assert out["best_step"] == r[np.argmin(r[:, 5]), 0]          # best = lowest K-step error
    assert len(r) < 80                                            # stopped early
    assert abs(rep.held_out()[3] - r[:, 5].min()) < 1e-5          # best weights restored


def test_input_sensitivity_catches_a_move_only_latent():
    import torch
    from jepa.tools.diagnostics import input_sensitivity

    class MoveOnly(torch.nn.Module):                     # ignores the frames: the Push-T failure
        def forward(self, frames, push):
            return torch.cat([push, push ** 2], 1)

    class FramesToo(torch.nn.Module):
        def forward(self, frames, push):
            return torch.cat([frames.flatten(1)[:, :2], push], 1)

    f, p = torch.rand(64, 2, 8, 8), torch.rand(64, 2)
    a, b = input_sensitivity(MoveOnly(), f, p), input_sensitivity(FramesToo(), f, p)
    assert a["z_std_move_zeroed"] < 1e-6 and a["z_change_frames_shuffled"] < 1e-6
    assert b["z_std_move_zeroed"] > 0.1 and b["z_change_frames_shuffled"] > 0.1


def test_state_probe_reads_what_is_there():
    from jepa.tools.diagnostics import state_probe
    rng = np.random.default_rng(0)
    y = rng.normal(size=(2000, 2)); z = np.column_stack([y[:, 0], rng.normal(size=2000)])   # y0 is in z, y1 is not
    r = state_probe(z[:1500], y[:1500], z[1500:], y[1500:], names=["in", "out"], steps=500)
    assert r["in"][0] > 0.95 and r["out"][0] < 0.1 and r["out"][1] < 0.1
