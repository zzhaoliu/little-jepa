"""Training diagnostics: the standard checks every training run in this project gets.

Why (E41, 2026-11-20): the world model was trained 3k steps for 40 experiments while its
held-out error was still falling. One learning curve would have shown it. So:

  WorldModelReport  for the JEPA world model (encoder + predictor). Every `every` steps:
                    train MSE (mean over the last `every` steps); on held-out records never
                    trained on: one-step error and K-step error (the predictor chained on its
                    own outputs, as the planner uses it; E42: one-step error alone missed what
                    the task saw), each divided by the variance of z (the latent's scale moves
                    during training, so raw MSE can mislead); z spread (collapse watch).
                    finish() -> numbers + a PNG with a smooth fitted trend over the raw points.
                    No verdict: E42 showed a fixed threshold flips at random on a flat curve
                    (checkpoint noise about +-15%). Read the trend; decide as a person.
  rank tests        avg_rank, spearman, affine_r2: for COSTS (critics). A planner only uses
                    order and relative margins, so judge a cost by order (ties averaged) or by
                    the fit after rescaling, never by raw values (E38). A TD critic's loss is
                    not a learning curve (its target moves): use these on held-out states.

Use:
    hf, hp, _ = data_maker(held_world, 5000, n_pushes=HELD_PUSHES)        # K = 10 chained steps
    rep = WorldModelReport(agent, hf, hp, every=steps // 24)               # >= 20 checkpoints
    agent.train(batches(...), steps, on_step=rep.on_step, log=rep.log)
    out = rep.finish("out/curve.png", title="...")
"""
import numpy as np
import torch

HELD_PUSHES = 11                  # held-out records: 12 frames, 11 pushes -> one-step AND 10-step errors


# ---------------- order-based checks for costs ----------------
def avg_rank(x):
    """Ranks 0..n-1 with TIES AVERAGED (truths in whole pushes are full of ties; breaking ties
    by list order biased E38's first numbers)."""
    x = np.asarray(x, float)
    r = np.empty(len(x)); r[np.argsort(x, kind="mergesort")] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    """Rank correlation (ties averaged): 1 = same order, 0 = no relation."""
    return float(np.corrcoef(avg_rank(x), avg_rank(y))[0, 1])


def affine_r2(v, t):
    """R^2 of truth t after the best a * v + b: how well v matches t once scale and shift are free."""
    v, t = np.asarray(v, float), np.asarray(t, float)
    A = np.stack([v, np.ones_like(v)], 1)
    res = t - A @ np.linalg.lstsq(A, t, rcond=None)[0]
    return float(1 - (res ** 2).sum() / ((t - t.mean()) ** 2).sum())


# ---------------- learning curves ----------------
def trend(x, y, frac=0.4, log=True):
    """Smooth fitted trend (LOWESS: at each point, a straight line fitted to the nearest `frac`
    of points, weighted by closeness (tricube)). Assumes no shape, so it can't invent a plateau
    or a fall; it only averages out checkpoint noise. log=True fits log(y) (errors span decades)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    yy = np.log(y) if log else y
    k = max(3, int(np.ceil(frac * len(x))))
    out = np.empty_like(yy)
    for i, x0 in enumerate(x):
        d = np.abs(x - x0); h = np.sort(d)[k - 1] or 1.0
        w = np.clip(1 - (d / (h * 1.0001)) ** 3, 0, None) ** 3
        A = np.stack([np.ones_like(x), x - x0], 1) * np.sqrt(w)[:, None]
        out[i] = np.linalg.lstsq(A, yy * np.sqrt(w), rcond=None)[0][0]
    return np.exp(out) if log else out


class WorldModelReport:
    """Learning curve for agent.train. held_frames (n, P+1, res, res), held_pushes (n, P, 2):
    P = 2 gives the one-step error only; P = HELD_PUSHES (11) also gives the 10-step error.
    Use about 24 checkpoints (every = steps // 24)."""

    def __init__(self, agent, held_frames, held_pushes, every=500, patience=None):
        """patience: early stopping. Keep the weights of the checkpoint with the lowest held-out
        K-step error; stop after `patience` checkpoints without a new lowest; finish() puts the
        best weights back. None: train all steps, keep the last weights."""
        self.agent, self.every, self.patience = agent, every, patience
        dev = next(agent.encoder.parameters()).device
        self.hf = torch.from_numpy(np.asarray(held_frames, np.float32)).to(dev)
        self.hp = torch.from_numpy(np.asarray(held_pushes, np.float32)).to(dev)
        self.best = None                                # (K-step error, step, weights on cpu)
        self.K = self.hp.shape[1] - 1                   # chained prediction steps available
        self.log = {}                                   # filled by agent.train(log=...)
        self.rows = []      # (step, train mse, held 1-step mse, held 1-step / var z, z spread, held K-step / var z)

    def held_out(self):
        """-> (1-step mse, 1-step mse / var z, z spread, K-step mse / var z)."""
        enc, pred, f, p = self.agent.encoder, self.agent.predictor, self.hf, self.hp
        with torch.no_grad():
            z = enc(f[:, 0:2], p[:, 0])
            for k in range(1, self.K + 1):
                target = enc(f[:, k:k + 2], p[:, k])
                z = pred(z, p[:, k])                    # chained on its own output
                rel = ((z - target) ** 2).mean().item() / target.var(0).mean().item()
                if k == 1:
                    one = (((z - target) ** 2).mean().item(), rel, target.std(0).mean().item())
            return (*one, rel)

    def on_step(self, step):
        """Record a checkpoint every `every` steps. -> True when early stopping says stop."""
        if step % self.every:
            return False
        tr = float(np.mean(self.log["mse"][-self.every:]))
        ho, rel, spread, relK = self.held_out()
        self.rows.append((step, tr, ho, rel, spread, relK))
        if self.patience is None:
            return False
        if self.best is None or relK < self.best[0]:
            cpu = lambda m: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            self.best = (relK, step, cpu(self.agent.encoder), cpu(self.agent.predictor))
        return (len(self.rows) - 1 - [r[0] for r in self.rows].index(self.best[1])) >= self.patience

    def finish(self, path=None, title=""):
        """-> dict(rows, K, change1, changeK, gap). No verdict. change = relative change of the
        fitted trend over the last quarter of training (negative = still falling), as information.
        gap = held-out / train one-step MSE over the last 3 checkpoints (growing: over-fitting)."""
        if self.best is not None:                       # early stopping: put the best weights back
            self.agent.encoder.load_state_dict(self.best[2]); self.agent.predictor.load_state_dict(self.best[3])
        r = np.array(self.rows)
        s = r[:, 0]
        t1, tK = trend(s, r[:, 3]), trend(s, r[:, 5])
        q = int(np.argmin(np.abs(s - s[-1] * 0.75)))
        out = dict(rows=r.tolist(), K=self.K, change1=float(t1[-1] / t1[q] - 1), changeK=float(tK[-1] / tK[q] - 1),
                   gap=float(r[-3:, 2].mean() / max(r[-3:, 1].mean(), 1e-12)),
                   best_step=None if self.best is None else int(self.best[1]))
        if path:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
            ax[0].plot(s, r[:, 1], ".", alpha=.4, color="C0"); ax[0].plot(s, trend(s, r[:, 1]), color="C0", label="train")
            ax[0].plot(s, r[:, 2], ".", alpha=.4, color="C1"); ax[0].plot(s, trend(s, r[:, 2]), color="C1", label="held out")
            ax[0].set_yscale("log"); ax[0].set_title(f"one-step MSE (gap held/train {out['gap']:.2f})", fontsize=9); ax[0].legend()
            ax[1].plot(s, r[:, 3], ".", alpha=.4); ax[1].plot(s, t1); ax[1].set_yscale("log")
            ax[1].set_title(f"held-out 1-step / var(z): trend {out['change1']:+.0%} over last quarter", fontsize=9)
            if self.K > 1:
                ax[2].plot(s, r[:, 5], ".", alpha=.4, color="C2"); ax[2].plot(s, tK, color="C2"); ax[2].set_yscale("log")
                ax[2].set_title(f"held-out {self.K}-step / var(z): trend {out['changeK']:+.0%} over last quarter", fontsize=9)
            ax[3].plot(s, r[:, 4]); ax[3].set_title("z spread (collapse watch)", fontsize=9)
            for a in ax:
                a.set_xlabel("training steps")
            fig.suptitle(title + "  (dots = checkpoints, line = fitted trend)", fontsize=10)
            fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)
        return out


# ---------------- is the latent about the world? ----------------
# Why (Push-T, 2026-11-22): a CNN world model reached a tiny held-out error while its encoder
# ignored the images completely: z was a function of the previous move only (zeroing the move made
# z constant), and the predictor is given the move, so prediction was trivial. A low prediction
# error does not mean the latent describes the world. These two checks catch it.

def input_sensitivity(encoder, frames, pushes):
    """How much of z comes from the FRAMES vs the PREVIOUS MOVE? Encode the same records three
    ways: as they are, with the move set to zero, and with the frames shuffled between records.
    -> dict(z_std, z_std_move_zeroed, z_change_frames_shuffled) (means over dimensions).
    A latent that ignores the images has z_std_move_zeroed ~ 0 and z_change_frames_shuffled ~ 0."""
    with torch.no_grad():
        z = encoder(frames, pushes)
        z0 = encoder(frames, torch.zeros_like(pushes))
        zs = encoder(frames[torch.randperm(len(frames))], pushes)
    return dict(z_std=float(z.std(0).mean()), z_std_move_zeroed=float(z0.std(0).mean()),
                z_change_frames_shuffled=float((zs - z).norm(dim=1).mean() / z.std(0).norm()))


def state_probe(z_train, y_train, z_test, y_test, names=None, steps=3000, seed=0):
    """How well can the TRUE state be read from z (simulation only)? A linear readout (least
    squares) and a small MLP (2 x 256), fitted on train, scored on test: R^2 per state variable.
    -> dict(name -> (linear R^2, MLP R^2))."""
    zt, yt, zh, yh = (np.asarray(x, np.float32) for x in (z_train, y_train, z_test, y_test))
    Z = lambda z: np.hstack([z, np.ones((len(z), 1), np.float32)])
    lin = Z(zh) @ np.linalg.lstsq(Z(zt), yt, rcond=None)[0]
    torch.manual_seed(seed)
    mu, sd = yt.mean(0), yt.std(0) + 1e-8
    net = torch.nn.Sequential(torch.nn.Linear(zt.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 256),
                              torch.nn.ReLU(), torch.nn.Linear(256, yt.shape[1]))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    X, Y = torch.from_numpy(zt), torch.from_numpy((yt - mu) / sd)
    for _ in range(steps):
        k = torch.randint(0, len(X), (256,))
        loss = ((net(X[k]) - Y[k]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        mlp = net(torch.from_numpy(zh)).numpy() * sd + mu
    r2 = lambda p, k: float(1 - ((p[:, k] - yh[:, k]) ** 2).mean() / yh[:, k].var())
    names = names or [f"y{k}" for k in range(yt.shape[1])]
    return {n: (r2(lin, k), r2(mlp, k)) for k, n in enumerate(names)}

