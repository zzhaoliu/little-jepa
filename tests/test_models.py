"""Shape checks for brain.py. Run: python -m pytest test_brain.py -q"""
import torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor, OraclePredictor
from jepa.models.sigreg import sigreg
from jepa.planning.cem import CEM

N, R, D = 4, 32, 16
LOW, HIGH = torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 1.0])


def check(x, shape):
    assert isinstance(x, torch.Tensor), f"expected torch, got {type(x)}"
    assert tuple(x.shape) == shape, f"expected shape {shape}, got {tuple(x.shape)}"
    assert x.dtype == torch.float32, f"expected float32, got {x.dtype}"


def test_encoder():
    z = Encoder(R, D)(torch.rand(N, 2, R, R), torch.zeros(N, 2))
    check(z, (N, D))


def test_predictor():
    check(Predictor(D)(torch.randn(N, D), torch.zeros(N, 2)), (N, D))


def test_sigreg():
    dirs = torch.nn.functional.normalize(torch.randn(D, 64), dim=0)
    s = sigreg(torch.randn(256, D), dirs)
    assert s.shape == () and s.item() >= 0, "sigreg must return one non-negative number"


def test_sigreg_detects_collapse():
    """A collapsed z (all the same) must score much worse than a real Gaussian."""
    dirs = torch.nn.functional.normalize(torch.randn(D, 64), dim=0)
    assert sigreg(torch.zeros(256, D), dirs) > 10 * sigreg(torch.randn(256, D), dirs)


def test_cem():
    a = CEM(horizon=3, n_samples=20, n_elites=5, n_iters=2)(
        torch.randn(N, D), torch.randn(N, D), Predictor(D), LOW, HIGH)
    check(a, (N, 2))
    assert (LOW <= a).all() and (a <= HIGH).all(), "action outside the box"
    assert not a.requires_grad, "planner must run under no_grad"


def test_oracle_predictor():
    check(OraclePredictor(PointMassWorld())(torch.rand(N, 4), torch.zeros(N, 2)), (N, 4))


def test_ensemble_predictor():
    """(N, D) in -> (K, N, D) out; (K, N, D) in -> each member continues its own z."""
    from jepa.models.predictors import EnsemblePredictor
    ens = EnsemblePredictor(K=5, D=16)
    z, a = torch.randn(4, 16), torch.randn(4, 2)
    out = ens(z, a)
    assert out.shape == (5, 4, 16)
    assert ens(out, a).shape == (5, 4, 16)
    assert not torch.allclose(out[0], out[1])                # different starting weights
