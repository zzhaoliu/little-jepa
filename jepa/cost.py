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

Critic data: walks with rests (jepa.data.walks_with_rests) or own episodes with rests; the
moment right after `rest` zero pushes is a still goal moment (encode_goals).
Contract: docs/CONTRACTS.md, section "Cost". torch float32, batch-first.
"""
import numpy as np
import torch

REST = 3                                     # zero pushes in a row that make a moment a goal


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


def critic_net(hidden=128, D=16):
    """(z_here, z_goal) concatenated (N, 2D) -> pushes to go (N, 1). hidden: width (E38 sweep).
    D = 4 for a critic on the TRUE state (E44)."""
    return torch.nn.Sequential(torch.nn.Linear(2 * D, hidden), torch.nn.ReLU(),
                               torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))


# ---------------- critic data ----------------
def encode_goals(world, enc, states, acts, rest=REST, goals="rest"):
    """One critic source (walks or episodes with rests): states (W, T+1, 4), pushes (W, T, 2)
    -> z (W, T, D) moments, zg (W, T, D) goal latents, gw, gt = goal moments (walk, moment - 1).
    Moment t (1..T): frames (t-1, t) + the push between them.
    goals="rest" (E13-E33): goal format = deployment format: frame t twice, zero push ("there,
      still"). Goal moments: the last `rest` pushes were zero, known from the agent's own pushes
      (no threshold, no sensor).
    goals="any" (E34, recipe A): EVERY moment is a goal moment, encoded as it was seen (its own
      z: two frames + the push between them, so a moving moment is a moving goal). Still goals
      are not special: a moment after zero pushes simply looks still. A task's goal
      (frame twice, zero push) is one such still moment."""
    W, T = acts.shape[:2]
    if enc is None:                                       # E44: TRUE state, no encoder, no pixels
        st = torch.from_numpy(states.astype(np.float32))
        z = st[:, 1:]                                     # moment t = the state after push t-1
        zg = torch.cat([z[..., :2], torch.zeros_like(z[..., 2:])], -1)   # "there, still"
        if goals == "any":
            gw, gt = torch.ones(W, T, dtype=torch.bool).nonzero(as_tuple=True)
            return z, z, gw, gt
        zero = torch.from_numpy((acts == 0).all(2)); ok = torch.zeros_like(zero)
        for t in range(rest, T + 1):
            ok[:, t - 1] = zero[:, t - rest:t].all(1)
        gw, gt = ok.nonzero(as_tuple=True)
        return z, zg, gw, gt
    imgs = torch.from_numpy(np.stack([world.render(x) for x in states.transpose(1, 0, 2)], 1))  # (W, T+1, res, res)
    acts_t = torch.from_numpy(acts)
    with torch.no_grad():
        z = torch.stack([enc(imgs[:, t - 1:t + 1], acts_t[:, t - 1]) for t in range(1, T + 1)], 1)
        zg = torch.stack([enc(torch.stack([imgs[:, t], imgs[:, t]], 1), torch.zeros(W, 2))
                          for t in range(1, T + 1)], 1)    # (W, T, D), index t-1
    if goals == "any":
        gw, gt = torch.ones(W, T, dtype=torch.bool).nonzero(as_tuple=True)
        return z, z, gw, gt
    zero = torch.from_numpy((acts == 0).all(2))           # (W, T): push t-1 was zero
    ok = torch.zeros_like(zero)
    for t in range(rest, T + 1):
        ok[:, t - 1] = zero[:, t - rest:t].all(1)
    gw, gt = ok.nonzero(as_tuple=True)                    # gt = j - 1
    return z, zg, gw, gt


def _mixer(sources, draw, extra_frac):
    """Batch maker: from one source, or a fraction extra_frac of every batch from the second."""
    def batch(n):
        if len(sources) == 1:
            return draw(sources[0], n)
        m = int(n * extra_frac)
        a, b = draw(sources[0], n - m), draw(sources[1], m)
        return tuple(torch.cat([x, y]) for x, y in zip(a, b))
    return batch


# ---------------- trainers ----------------
def train_hindsight(world, enc, walks, seed=0, verbose=True, extra=None, extra_frac=0.5, steps=5000):
    """Counted labels (E13): example (moment i, goal moment j >= i, same walk) -> label j - i.
    Asymmetric squared error (overestimates cost 0.9, underestimates 0.1): leans low.
    extra: optional second source (states, pushes) with rests. -> critic net."""
    states, acts = walks
    z, zg, gw, gt = encode_goals(world, enc, states, acts)
    speed = np.linalg.norm(states[gw.numpy(), gt.numpy() + 1, 2:], axis=1)   # answer key: check only
    if verbose: print(f"  seed {seed}: {len(gw)} goal moments, speed there: max {speed.max():.3f}, "
          f"mean {speed.mean():.4f} (still = < 0.05)")
    src = [(z, zg, gw, gt)]
    if extra is not None:
        src.append(encode_goals(world, enc, *extra))

    def draw(source, n):
        z, zg, gw, gt = source
        k = torch.randint(0, len(gw), (n,))
        w, j = gw[k], gt[k]
        i = (torch.rand(n) * (j + 1).float()).long()       # 0 <= i <= j (indices of moments)
        return z[w, i], zg[w, j], (j - i).float()

    batch = _mixer(src, draw, extra_frac)
    critic = critic_net()
    opt = torch.optim.Adam(critic.parameters(), 1e-3)
    for _ in range(steps):
        zh, g, k = batch(1024)
        err = k - critic(torch.cat([zh, g], 1)).squeeze(1)
        loss = (torch.where(err < 0, 0.9, 0.1) * err ** 2).mean()   # asymmetric: leans low
        opt.zero_grad(); loss.backward(); opt.step()
    zh, g, k = batch(20000)
    with torch.no_grad():
        p = critic(torch.cat([zh, g], 1)).squeeze(1)
    if verbose: print(f"           mean label {k.mean():.1f} pushes, mean prediction {p.mean():.1f}, "
          f"at the goal itself (label 0) predicts {p[k == 0].mean():.2f}")
    return critic


TD_K, TD_STEPS, TD_COPY_EVERY, TD_BATCH = 8, 20000, 400, 1024


def train_td(world, enc, predictor, walks, seed=0, verbose=True, extra=None, extra_frac=0.5,
             log=None, on_copy=None, K=None, steps=None, copy_every=None, batch_size=None, init=None,
             goals="rest", hidden=128):
    """The step rule (E28). Example = moment i, its real next moment i+1, goal moment j >= i.
      target = 0                                       if i == j
      target = 1 + min over candidates of V_slow(candidate, z_goal), clamped at >= 0, otherwise
      candidates = real next z + predictor(z_i, push) for "stay" (zero) and K-1 random pushes
    V_slow = a copy of the critic's weights, refreshed every copy_every steps; used ONLY to make
    targets. Loss: plain squared error. Encoder and predictor are frozen.
    extra: optional own episodes (states, pushes) with rests. on_copy(step, critic): a hook at
    every refresh. init: optional critic to start from (fine-tuning, E30).
    goals: "rest" (goal moments after rests, still format) or "any" (every moment, its own z;
    E34). enc=None + predictor=OraclePredictor: the critic works on the TRUE state (E44).
    -> critic net."""
    K, steps = K or TD_K, steps or TD_STEPS
    copy_every, B = copy_every or TD_COPY_EVERY, batch_size or TD_BATCH
    torch.manual_seed(seed)
    sources = [encode_goals(world, enc, st, ac, goals=goals) for st, ac in [walks] + ([extra] if extra is not None else [])]
    low, high = torch.from_numpy(world.action_low), torch.from_numpy(world.action_high)

    def draw(source, n):
        z, zg, gw, gt = source
        k = torch.randint(0, len(gw), (n,))
        w, j = gw[k], gt[k]
        i = (torch.rand(n) * (j + 1).float()).long()                  # 0 <= i <= j
        nxt = torch.clamp(i + 1, max=z.shape[1] - 1)                   # real next moment (unused if i == j)
        return z[w, i], z[w, nxt], zg[w, j], (i == j)

    batch = _mixer(sources, draw, extra_frac)
    D = sources[0][0].shape[-1]                                      # 16 (z) or 4 (true state)
    critic, slow = critic_net(hidden, D), critic_net(hidden, D)
    if init is not None:
        critic.load_state_dict(init.state_dict())
    slow.load_state_dict(critic.state_dict())
    opt = torch.optim.Adam(critic.parameters(), 1e-3)
    V = lambda c, z, g: c(torch.cat([z, g], 1)).squeeze(1)
    for step in range(steps):
        zh, zn, g, at_goal = batch(B)
        with torch.no_grad():
            pushes = low + (high - low) * torch.rand(K, B, 2)
            pushes[0] = 0                                               # "stay" is always a candidate
            cands = [zn] + [predictor(zh, pushes[k]) for k in range(K)]
            best = torch.stack([V(slow, c, g) for c in cands]).min(0).values.clamp(min=0)
            target = torch.where(at_goal, torch.zeros_like(best), 1 + best)
        loss = ((V(critic, zh, g) - target) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % copy_every == 0:
            slow.load_state_dict(critic.state_dict())
            if log is not None:
                log.append((step + 1, loss.item(), target.mean().item()))
            if on_copy is not None:
                on_copy(step + 1, critic)
    if verbose:
        zh, zn, g, at_goal = batch(20000)
        with torch.no_grad():
            p = V(critic, zh, g)
        print(f"  seed {seed}: TD critic mean prediction {p.mean():.1f} pushes, at the goal itself "
              f"{p[at_goal].mean():.2f}, last loss {loss.item():.2f}", flush=True)
    return critic


# ---------------- quasimetric critic (QRL; E36) ----------------
# Explained slowly in docs/CRITIC-QRL.md. Teaching toy: experiments/toy_quasimetric.py.
QRL_K, QRL_STEPS, QRL_BATCH = 8, 20000, 1024
QRL_SATURATE, QRL_SLACK, QRL_LAM_LR = 20.0, 0.001, 5.0


class Quasimetric(torch.nn.Module):
    """d(z, g) = |e(z) - e(g)| + max_k relu(a_k(g) - a_k(z)), with (e, a) = phi(z), phi an MLP.
    For ANY weights: d(z, z) = 0, d >= 0, d(x, z) <= d(x, y) + d(y, z); and d(z, g) != d(g, z)
    is allowed (the one-way part). Output in pushes. z (M, D), g (M, D) -> (M,)."""
    def __init__(self, D=16, hidden=128, k=16):
        super().__init__()
        self.k = k
        self.phi = torch.nn.Sequential(torch.nn.Linear(D, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, 2 * k))

    def forward(self, z, g):
        fz, fg = self.phi(z), self.phi(g)
        sym = (fz[:, :self.k] - fg[:, :self.k]).norm(dim=1)
        one_way = torch.relu(fg[:, self.k:] - fz[:, self.k:]).max(1).values
        return sym + one_way


class QuasimetricCost:
    """Cost term for CEM: d(imagined z, z_goal), in pushes."""
    uses_push = False

    def __init__(self, d):
        self.d = d

    def __call__(self, z, z_goal):
        return self.d(z, z_goal)


def train_qrl(world, enc, predictor, walks, seed=0, verbose=True, extra=None, extra_frac=0.5,
              log=None, steps=None, K=None, batch_size=None, saturate=None, local_frac=0.0, local_h=10,
              snap=None, link_frac=0.0, hidden=128, snap_at=(5000, 10000)):
    """Quasimetric critic by QRL (Wang et al. 2023). Two forces, no bootstrapped target:
      CONSTRAINT: every one-push transition costs <= 1: d(z_t, z_next) <= 1 for the REAL next
                  moment and for K imagined ones, predictor(z_t, push) with push = "stay" and
                  K-1 random pushes (the same candidates train_td uses).
      SPREAD:     random pairs of moments (any walk, any order) pushed apart: loss
                  softplus(saturate - d), so the push fades above `saturate` pushes.
    A multiplier lam weighs the constraint and adjusts itself: up while the mean squared
    violation is above QRL_SLACK, down below it. Goals are ANY moments in their own format;
    a task goal (frame twice, zero push) is a still moment's z. Encoder, predictor frozen.
    extra: optional own episodes (states, pushes), a fraction extra_frac of every batch.
    log: list; gets (step, spread loss, violation, lam, d of transitions) every 1000 steps.
    local_frac (E37): this fraction of the spread pairs are LOCAL: two moments of the same walk
      1..local_h moments apart, in random order. Random pairs over 90,000 moments are almost
      never close, so without them short distances get no upward pull (E36). QRL's theory
      allows any distribution of spread pairs; this only changes which pairs get pulled.
    snap(step, d): optional hook at the steps in snap_at (convergence look; default 5000, 10000).
    link_frac (E38, learner's idea): this fraction of the spread pairs are the step's own one-push
      LINKS (real next + imagined). Spread then pulls each link up toward its ceiling of 1, so
      one-push distances (e.g. "moving at the goal" -> "braked") get pulled to their real size.
    hidden: phi's width (E38 capacity check).
    -> Quasimetric (in pushes)."""
    K, steps = K or QRL_K, steps or QRL_STEPS
    B, sat = batch_size or QRL_BATCH, saturate or QRL_SATURATE
    torch.manual_seed(seed)
    sources = [encode_goals(world, enc, st, ac, goals="any")[0] for st, ac in [walks] + ([extra] if extra is not None else [])]
    low, high = torch.from_numpy(world.action_low), torch.from_numpy(world.action_high)

    def draw(z, n):                                            # transitions + random pairs from one source
        W, T = z.shape[:2]
        w, t = torch.randint(0, W, (n,)), torch.randint(0, T - 1, (n,))
        p = z.reshape(-1, z.shape[2])[torch.randint(0, W * T, (n,))]
        q = z.reshape(-1, z.shape[2])[torch.randint(0, W * T, (n,))]
        m = int(n * local_frac)
        if m:                                                   # local pairs: same walk, 1..local_h apart
            lw = torch.randint(0, W, (m,))
            gap = torch.randint(1, local_h + 1, (m,))
            i = (torch.rand(m) * (T - gap).clamp(min=1).float()).long()
            j = (i + gap).clamp(max=T - 1)
            flip = torch.rand(m) < 0.5
            a, b = torch.where(flip, j, i), torch.where(flip, i, j)
            p[:m], q[:m] = z[lw, a], z[lw, b]
        return z[w, t], z[w, t + 1], p, q

    batch = _mixer(sources, draw, extra_frac)
    d = Quasimetric(sources[0].shape[2], hidden=hidden)
    opt = torch.optim.Adam(d.parameters(), 1e-3)
    lam = 1.0
    for step in range(steps):
        zt, zn, p, q = batch(B)
        with torch.no_grad():
            pushes = low + (high - low) * torch.rand(K, B, 2)
            pushes[0] = 0                                       # "stay"
            imagined = torch.cat([predictor(zt, pushes[k]) for k in range(K)])
        a, b = torch.cat([zt, zt.repeat(K, 1)]), torch.cat([zn, imagined])
        dist = d(a, b)
        violation = (torch.relu(dist - 1) ** 2).mean()
        m = int(B * link_frac)
        if m:                                                   # part of the spread on the links themselves
            pick = torch.randint(0, len(dist), (m,))
            pair_d = torch.cat([d(p[m:], q[m:]), dist[pick]])
        else:
            pair_d = d(p, q)
        spread = torch.nn.functional.softplus(sat - pair_d).mean()
        loss = spread + lam * violation
        opt.zero_grad(); loss.backward(); opt.step()
        lam = max(0.0, lam + QRL_LAM_LR * (violation.item() - QRL_SLACK))
        if log is not None and (step + 1) % 1000 == 0:
            log.append((step + 1, spread.item(), violation.item(), lam, dist.mean().item()))
        if snap is not None and (step + 1) in snap_at:
            snap(step + 1, d)
    if verbose:
        print(f"    QRL critic: {steps} steps, final violation {violation.item():.4f}, lam {lam:.1f}")
    return d
