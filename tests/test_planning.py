"""Cost module: shapes, the weighted sum, and the planner calling push-aware terms."""
import torch
from jepa.planning.costs import LatentDistance, Learned, Effort, Total
from jepa.planning.critics import critic_net
from jepa.planning.cem import CEM
from jepa.models.predictors import Predictor


def test_terms_shapes():
    z, g, p = torch.randn(7, 16), torch.randn(7, 16), torch.rand(7, 2)
    assert LatentDistance()(z, g).shape == (7,)
    assert Learned(critic_net())(z, g).shape == (7,)
    assert Effort()(z, g, p).shape == (7,)


def test_total_is_weighted_sum():
    z, g, p = torch.randn(5, 16), torch.randn(5, 16), torch.rand(5, 2)
    t = Total((2.0, LatentDistance()), (0.5, Effort()))
    assert t.uses_push
    assert torch.allclose(t(z, g, p), 2 * LatentDistance()(z, g) + 0.5 * Effort()(z, g, p))


def test_effort_is_zero_for_stay():
    assert Effort()(None, None, torch.zeros(3, 2)).eq(0).all()


def test_planner_uses_push_aware_cost():
    """With a huge effort weight, the best plan is (almost) not to push at all."""
    torch.manual_seed(0)
    cem = CEM(n_samples=200, n_iters=4, cost=Total((1.0, LatentDistance()), (1e4, Effort())))
    push = cem(torch.randn(3, 16), torch.randn(3, 16), Predictor(16), -torch.ones(2), torch.ones(2))
    assert push.shape == (3, 2) and push.abs().max() < 0.2


def test_any_goals_every_moment_is_a_goal_in_its_own_format():
    import numpy as np
    from jepa.worlds.point_mass import PointMassWorld
    from jepa.data.random_walks import walks_with_rests
    from jepa.models.encoders import Encoder
    from jepa.planning.critics import encode_goals
    w = PointMassWorld(seed=0); st, ac = walks_with_rests(w, 5, T=6)
    z, zg, gw, gt = encode_goals(w, Encoder(w.res, 16), st, ac, goals="any")
    assert z.shape == (5, 6, 16) and (zg == z).all() and len(gw) == 30


def test_quasimetric_rules_hold_for_any_weights():
    import torch
    from jepa.planning.critics import Quasimetric
    d = Quasimetric(16); x, y, z = torch.randn(3, 500, 16)
    assert d(x, x).abs().max() < 1e-5                          # 0 from a state to itself
    assert (d(x, y) >= 0).all()                                # never negative
    assert (d(x, z) <= d(x, y) + d(y, z) + 1e-5).all()         # triangle
