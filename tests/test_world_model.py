"""jepa/models/world_model.py: shapes, residual predictor, k-step error, latent_shape."""
import numpy as np
import torch
from jepa.models.world_model import WorldModel, latent_shape


def test_shapes_and_step():
    torch.manual_seed(0)
    wm = WorldModel(D=16, width=8)
    f, m = torch.rand(4, 3, 3, 64, 64), torch.rand(4, 2, 2) * 2 - 1
    assert wm.encode(f).shape == (4, 3, 16)
    out = wm.step(f, m)
    assert np.isfinite(out["loss"]) and out["grad_enc"] > 0 and out["grad_pred"] > 0
    assert len(wm.dead_units(f[:, 0])) == 4
    e1, ek = wm.k_step_error(torch.rand(2, 6, 3, 64, 64), torch.rand(2, 5, 2))
    assert np.isfinite(e1) and np.isfinite(ek)


def test_predictor_starts_near_identity_residual():
    torch.manual_seed(0)
    wm = WorldModel(D=16, width=8)
    z = torch.randn(5, 16)
    for p in wm.pred.net[-1].parameters():
        torch.nn.init.zeros_(p)
    assert torch.allclose(wm.pred(z, z, torch.zeros(5, 2), torch.zeros(5, 2)), z)


def test_latent_shape():
    rng = np.random.default_rng(0)
    g = latent_shape(rng.normal(size=(1024, 16)))
    assert g["participation"] > 13 and g["sigreg_over_floor"] < 3
    a = rng.uniform(-1, 1, (1024, 2))
    sheet = np.tanh(a @ rng.normal(size=(2, 16)) * 2)          # a curved 2-D sheet in 16-D
    s = latent_shape(sheet)
    assert s["participation"] < 4 and s["sigreg_over_floor"] > 10


def test_bn_head_and_eval_mode():
    torch.manual_seed(0)
    wm = WorldModel(D=32, width=8, head="bn", head_hidden=64, n_dirs=128)
    f, m = torch.rand(4, 3, 3, 64, 64), torch.rand(4, 2, 2) * 2 - 1
    assert np.isfinite(wm.step(f, m)["loss"])
    wm.k_step_error(torch.rand(2, 6, 3, 64, 64), torch.rand(2, 5, 2))
    assert not wm.enc.training                                # checks run in eval mode
    wm.step(f, m); assert wm.enc.training


def test_plan_eval_runs_small():
    from jepa.evaluation.push_t import make_tasks, evaluate
    from jepa.planning.cem import cem_history as cem
    import jepa.evaluation.push_t as pe
    tasks = make_tasks(n=2, seed=7)
    assert len(tasks["start"]) == 2 and tasks["goal_frame"].dtype == np.uint8 and tasks["prev_moves"].shape == (2, 5, 2)
    wm = WorldModel(D=8, width=8)
    old = (pe.BUDGET, pe.EXEC); pe.BUDGET, pe.EXEC = 2, 1
    try:
        orig = pe.cem_history
        pe.cem_history = lambda *a, **k: orig(*a, samples=8, elites=2, rounds=2, horizon=3)
        r = evaluate(wm, tasks, verbose=False)
    finally:
        pe.BUDGET, pe.EXEC = old; pe.cem_history = orig
    assert 0 <= r["success_latched"] <= 1



def test_frameskip_model_windows_and_planning():
    from jepa.worlds.push_t import PushTWorld
    from jepa.data.push_t import explore, windows_fs, explore_turning
    from jepa.models.world_model import to_blocks
    import jepa.evaluation.push_t as pe
    d = explore(PushTWorld(seed=0), 3, length=12, seed=0)
    f, m = next(windows_fs(d, 4, fs=5))
    assert f.shape == (4, 3, 3, 64, 64) and m.shape == (4, 2, 10)
    fb, mb = to_blocks(d["frames"], d["actions"], 5)
    assert fb.shape[1] == 3 and mb.shape == (3, 2, 10)
    wm = WorldModel(D=8, width=8, fs=5)
    assert np.isfinite(wm.step(torch.from_numpy(f), torch.from_numpy(m))["loss"])
    tasks = pe.make_tasks(n=2, seed=7)
    orig = pe.cem_history; old = (pe.BUDGET, pe.EXEC); pe.BUDGET, pe.EXEC = 5, 5
    pe.cem_history = lambda *a, **k: orig(*a, samples=8, elites=2, rounds=2, horizon=10)
    try:
        r = pe.evaluate(wm, tasks, verbose=False)
    finally:
        pe.cem_history = orig; pe.BUDGET, pe.EXEC = old
    assert 0 <= r["success_latched"] <= 1
    dt = explore_turning(PushTWorld(seed=1), 3, length=8, seed=1)
    assert dt["frames"].shape[1] == 9


def test_lewm_predictor_is_causal_and_trains():
    import numpy as np
    from jepa.models.world_model import WorldModel
    torch.manual_seed(0); wm = WorldModel(device="cpu", predictor="lewm"); wm.pred.eval()
    z, a = torch.randn(4, 3, 16), torch.randn(4, 3, 2)
    out = wm.pred(z, a); z2, a2 = z.clone(), a.clone(); z2[:, 2] += torch.randn(4, 16); a2[:, 2] += torch.randn(4, 2)   # random: a constant shift is removed by LayerNorm
    out2 = wm.pred(z2, a2)
    assert out.shape == (4, 3, 16) and torch.allclose(out[:, :2], out2[:, :2], atol=1e-6) and not torch.allclose(out[:, 2], out2[:, 2])
    f, m = torch.rand(8, 4, 3, 64, 64), torch.rand(8, 3, 2)
    assert wm.step(f, m)["mse"] > 0
