"""Cost module: how bad is an imagined state, given the goal? (LeCun: cost = IC + TC.)

Word use: in LeCun's sense the WHOLE cost is the energy (energy-based model: low energy =
compatible with the goal). So no single term is called "energy" here; Effort is the push size.

The planner only calls a cost; it does not know which kind. A cost term is a callable
    term(z (M, D), z_goal (M, D))           -> (M,)      if term.uses_push is False
    term(z (M, D), z_goal (M, D), push (M, 2)) -> (M,)   if term.uses_push is True
called once per imagined step; the planner sums over the steps.

Terms
  LatentDistance  squared latent distance. No training. Fooled by the map's folds (E6-E10).
  Learned(net)    a trained critic: (z, z_goal) -> pushes to go. Trained by
                    train_hindsight  counted labels j - i on walks (E13)
                    train_td         the step rule, model-based best next push (E28)
  Effort          size of the push (fixed, IC). Known for free: the agent chose the push.
  Total           weighted sum of terms, e.g. Total((1, Learned(net)), (0.1, Effort())).

Critics and their trainers: jepa/planning/critics.py.
Critic data: walks with rests (jepa.data.walks_with_rests) or own episodes with rests; the
moment right after `rest` zero pushes is a still goal moment (encode_goals).
Contract: docs/archive/CONTRACTS.md, section "Cost". torch float32, batch-first.
"""
import torch


# ---------------- terms ----------------
class LatentDistance:
    uses_push = False

    def __call__(self, z, g):
        return ((z - g) ** 2).sum(dim=1)


class Learned:
    """A trained critic network as a cost term."""
    uses_push = False

    def __init__(self, net):
        self.net = net

    def __call__(self, z, g):
        return self.net(torch.cat([z, g], 1)).squeeze(1)


class Effort:
    """IC: effort of the push, sum of squares (0 for "stay", 2 for a full diagonal push)."""
    uses_push = True

    def __call__(self, z, g, push):
        return (push ** 2).sum(dim=1)


class Total:
    """Weighted sum of terms: Total((w1, term1), (w2, term2), ...)."""

    def __init__(self, *weighted_terms):
        self.terms = weighted_terms
        self.uses_push = any(t.uses_push for _, t in weighted_terms)

    def __call__(self, z, g, push=None):
        return sum(w * (t(z, g, push) if t.uses_push else t(z, g)) for w, t in self.terms)
