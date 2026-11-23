"""jepa/wm.py: shapes, residual predictor, k-step error, latent_shape."""
import numpy as np
import torch
from jepa.wm import WorldModel, latent_shape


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
