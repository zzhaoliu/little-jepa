"""Step 0 (teaching toy): TD critic vs quasimetric critic on a chain with a HOVER. About 1 min.

World: 6 states in a row, s0 .. s5. One push either moves one step forward (s -> s+1) or stays.
No way back. So the TRUE fewest pushes from s_i to s_j is j - i if j >= i, and IMPOSSIBLE if
j < i. Staying in place costs 0 pushes from a state to itself.

What the networks see: not the state number, but a 2-number observation
  x = (s / 5 + noise, noise), noise ~ N(0, 0.003)
so two visits to the same state look ALMOST the same, never exactly the same (like our z's).

Two datasets:
  WALKS: 300 short walks, 4 pushes each, starting anywhere (forward with chance 0.7, else stay).
         No single walk goes from s0 to s5: the long distances must be STITCHED from pieces.
  WALKS + HOVER: the walks + 50 "own episodes": s0 -> s5 in 5 pushes, then 20 more moments
         sitting at s5 (the episode can't stop; like our 40-push practice episodes).

Three ways to learn "pushes to go":
  COUNT   (E13 style): label = j - i, the number of moments between i and j in the same episode.
  TD      (our critic, recipe A): target 0 if i == j, else 1 + min of V_slow over
          {real next moment, imagined stay, imagined forward}. True model (no model error here).
  QRL     (quasimetric): d(x, y) built so that d(x, x) = 0, d >= 0, triangle inequality.
          Trained with two forces: CONSTRAINT d(x, x') <= 1 for every one-push transition
          (recorded or imagined: the same information TD's candidates use), and SPREAD: make d
          large for random pairs (saturating near 10). A multiplier lam balances them by itself.
Run: PYTHONPATH=. python experiments/two_room/toy_quasimetric.py   (prints the tables; log in out/)"""
import time, numpy as np, torch
torch.manual_seed(0)
rng = np.random.default_rng(0)
NOISE, S = 0.003, 5


def obs(s):
    """state numbers (n,) -> observations (n, 2): almost the same for the same state."""
    s = np.asarray(s, float)
    return np.stack([s / S + rng.normal(0, NOISE, len(s)), rng.normal(0, NOISE, len(s))], 1).astype(np.float32)


def make_walks(n=300, pushes=4):
    eps = []
    for _ in range(n):
        s = [int(rng.integers(0, S))]
        for _ in range(pushes):
            s.append(min(s[-1] + 1, S) if rng.random() < 0.7 else s[-1])
        eps.append(s)
    return eps


def make_hover(n=50, sit=20):
    return [list(range(S + 1)) + [S] * sit for _ in range(n)]


def to_moments(eps):
    """-> per episode: states (T,), observations (T, 2) (each moment its own noise)."""
    return [(np.array(e), torch.from_numpy(obs(e))) for e in eps]


def mlp(i, o, h=64):
    return torch.nn.Sequential(torch.nn.Linear(i, h), torch.nn.ReLU(), torch.nn.Linear(h, h), torch.nn.ReLU(),
                               torch.nn.Linear(h, o))


def sample_pairs(M, n):
    """(i, j) inside one episode, i <= j. -> x_i, x_next, x_j, s_i, i == j, j - i."""
    k = rng.integers(0, len(M), n)
    xi, xn, xj, si, same, gap = [], [], [], [], [], []
    for e in k:
        st, x = M[e]
        j = rng.integers(0, len(st)); i = rng.integers(0, j + 1)
        xi.append(x[i]); xn.append(x[min(i + 1, len(st) - 1)]); xj.append(x[j])
        si.append(st[i]); same.append(i == j); gap.append(j - i)
    return (torch.stack(xi), torch.stack(xn), torch.stack(xj), np.array(si),
            torch.tensor(same), torch.tensor(gap, dtype=torch.float32))


# ---------------- COUNT ----------------
def train_count(M, steps=3000):
    V = mlp(4, 1); opt = torch.optim.Adam(V.parameters(), 1e-3)
    for _ in range(steps):
        xi, _, xj, _, _, gap = sample_pairs(M, 256)
        loss = ((V(torch.cat([xi, xj], 1)).squeeze(1) - gap) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return lambda a, b: V(torch.cat([a, b], 1)).squeeze(1)


# ---------------- TD (recipe A, exact-index zero) ----------------
def train_td(M, steps=4000, copy_every=200):
    V, slow = mlp(4, 1), mlp(4, 1); slow.load_state_dict(V.state_dict())
    opt = torch.optim.Adam(V.parameters(), 1e-3)
    f = lambda net, a, b: net(torch.cat([a, b], 1)).squeeze(1)
    for step in range(steps):
        xi, xn, xj, si, same, _ = sample_pairs(M, 256)
        with torch.no_grad():
            stay, fwd = torch.from_numpy(obs(si)), torch.from_numpy(obs(np.minimum(si + 1, S)))
            best = torch.stack([f(slow, c, xj) for c in [xn, stay, fwd]]).min(0).values.clamp(min=0)
            target = torch.where(same, torch.zeros_like(best), 1 + best)
        loss = ((f(V, xi, xj) - target) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % copy_every == 0:
            slow.load_state_dict(V.state_dict())
    return lambda a, b: f(V, a, b)


# ---------------- QRL (quasimetric) ----------------
class Quasimetric(torch.nn.Module):
    """d(x, y) = |e(x) - e(y)| (a plain distance, symmetric) + max_k relu(a_k(y) - a_k(x))
    (one-way part). For ANY weights: d(x, x) = 0, d >= 0, d(x, z) <= d(x, y) + d(y, z)."""
    def __init__(self):
        super().__init__()
        self.net = mlp(2, 16)

    def forward(self, x, y):
        fx, fy = self.net(x), self.net(y)
        sym = (fx[:, :8] - fy[:, :8]).norm(dim=1)
        one_way = torch.relu(fy[:, 8:] - fx[:, 8:]).max(1).values
        return sym + one_way


def train_qrl(M, steps=4000, log=None, snap=None, model=None):
    """snap(step, d, lam, violation): optional hook at chosen steps (teaching trace).
    model: a list; the trained Quasimetric is appended to it (teaching look)."""
    d = Quasimetric(); opt = torch.optim.Adam(d.parameters(), 1e-3)
    if model is not None:
        model.append(d)
    if snap is not None:
        snap(0, d, 1.0, float("nan"))
    lam, lam_lr, slack = torch.tensor(1.0), 0.05, 0.001
    allx = torch.cat([x for _, x in M]); alls = np.concatenate([st for st, _ in M])
    for step in range(steps):
        xi, xn, _, si, _, _ = sample_pairs(M, 256)
        stay, fwd = torch.from_numpy(obs(si)), torch.from_numpy(obs(np.minimum(si + 1, S)))
        a, b = torch.cat([xi, xi, xi]), torch.cat([xn, stay, fwd])        # one-push transitions
        violation = (torch.relu(d(a, b) - 1) ** 2).mean()                  # CONSTRAINT: each push <= 1
        p, q = rng.integers(0, len(allx), 256), rng.integers(0, len(allx), 256)
        spread = torch.nn.functional.softplus(10 - d(allx[p], allx[q])).mean()   # SPREAD: push pairs apart (up to ~10)
        loss = spread + lam * violation
        opt.zero_grad(); loss.backward(); opt.step()
        lam = torch.clamp(lam + lam_lr * (violation.detach() - slack) * 100, min=0)   # multiplier: up if broken
        if log is not None and (step + 1) % 500 == 0:
            log.append((step + 1, spread.item(), violation.item(), lam.item()))
        if snap is not None and (step + 1) in (50, 250, 500, 1000, 2000, 4000):
            snap(step + 1, d, lam.item(), violation.item())
    return lambda x, y: d(x, y)


# ---------------- evaluation ----------------
def table(name, M, learners):
    rows = [("s0 -> s5", 0, 5, "5"), ("s0 -> s3", 0, 3, "3"), ("s2 -> s5", 2, 5, "3"),
            ("s3 -> s3 (same state)", 3, 3, "0"), ("s5 -> s0 (backwards)", 5, 0, "impossible")]
    print(f"\n=== {name} ===")
    print(f"  {'pair (fresh observations)':30s}{'truth':>12s}" + "".join(f"{k:>9s}" for k in learners))
    with torch.no_grad():
        for label, a, b, truth in rows:
            xa, xb = torch.from_numpy(obs([a] * 200)), torch.from_numpy(obs([b] * 200))
            print(f"  {label:30s}{truth:>12s}" + "".join(f"{f(xa, xb).mean().item():9.2f}" for f in learners.values()))
        hov = [x[S:] for st, x in M if len(st) > 10]
        if hov:
            xa = torch.cat([h[:-5] for h in hov]); xb = torch.cat([h[5:] for h in hov])   # hover moment t vs t+5
            print(f"  {'hover moment t -> t+5 (both s5)':30s}{'0':>12s}" + "".join(f"{f(xa, xb).mean().item():9.2f}" for f in learners.values()))
            xa = torch.cat([h[:1] for h in hov]); xb = torch.cat([h[-1:] for h in hov])
            print(f"  {'first -> last hover moment':30s}{'0':>12s}" + "".join(f"{f(xa, xb).mean().item():9.2f}" for f in learners.values()))


def teach():
    """The trace for docs/explainers/QRL-CRITIC.md: how QRL's distances form on WALKS + HOVER, and what
    the two parts of d look like for one trained pair."""
    M = to_moments(make_walks()) + to_moments(make_hover())
    hov = [x[S:] for st, x in M if len(st) > 10]
    ha, hb = torch.cat([h[:1] for h in hov]), torch.cat([h[-1:] for h in hov])

    def snap(step, d, lam, viol):
        with torch.no_grad():
            row = [d(torch.from_numpy(obs([0] * 200)), torch.from_numpy(obs([k] * 200))).mean().item() for k in range(1, S + 1)]
            back = d(torch.from_numpy(obs([S] * 200)), torch.from_numpy(obs([0] * 200))).mean().item()
            hv = d(ha, hb).mean().item()
        print(f"  {step:5d} | " + " ".join(f"{v:5.2f}" for v in row) + f" | {hv:5.2f} | {back:6.2f} | {lam:5.1f} | {viol:.4f}")
    print("How the distances form (WALKS + HOVER). Columns: d(s0 -> s1 .. s5) | first -> last hover moment | "
          "s5 -> s0 | multiplier | violation")
    model = []
    train_qrl(M, snap=snap, model=model)
    d = model[0]
    with torch.no_grad():
        x0, x5 = torch.from_numpy(obs([0])), torch.from_numpy(obs([S]))
        for a, b, name in [(x0, x5, "s0 -> s5"), (x5, x0, "s5 -> s0")]:
            fa, fb = d.net(a), d.net(b)
            sym = (fa[:, :8] - fb[:, :8]).norm(dim=1).item()
            one = torch.relu(fb[:, 8:] - fa[:, 8:]).max(1).values.item()
            print(f"  {name}: symmetric part {sym:.2f} + one-way part {one:.2f} = d {sym + one:.2f}")


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "teach":
    teach(); raise SystemExit

if __name__ == "__main__":
    walks = to_moments(make_walks())
    hover = to_moments(make_hover())
    for name, M in [("WALKS ONLY (no walk spans s0 -> s5: must stitch)", walks),
                    ("WALKS + HOVER (50 episodes sit at s5 for 20 moments)", walks + hover)]:
        t = time.time(); log = []
        learners = {"COUNT": train_count(M), "TD": train_td(M), "QRL": train_qrl(M, log=log)}
        table(name, M, learners)
        print(f"  QRL training, every 500 steps (step, spread loss, constraint violation, multiplier lam):")
        for r in log:
            print(f"    {r[0]:5d}  spread {r[1]:.3f}  violation {r[2]:.5f}  lam {r[3]:.2f}")
        print(f"  ({time.time() - t:.0f}s for all three)")
