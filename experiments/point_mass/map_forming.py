"""Watch the latent map form during training: latent distance to 4 goals, at ~45 moments
(dense early, sparse late). Same training as run.py. -> out/map_forming.gif
Run: PYTHONPATH=. python experiments/point_mass/map_forming.py"""
import numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from jepa.worlds.point_mass import PointMassWorld
from jepa.data.random_walks import data_maker, batches
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent

torch.manual_seed(0)
world = PointMassWorld(seed=0)
frames, pushes, states = data_maker(world, 30000)
agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high)

g = np.linspace(0, 1, 41); X, Y = np.meshgrid(g, g)
grid = np.stack([X.ravel(), Y.ravel()], 1)
GOALS = [(0.97, 0.66), (0.03, 0.12), (0.50, 0.50), (0.80, 0.20)]

def z_still(xy):
    s = np.hstack([xy, np.zeros_like(xy)]).astype(np.float32)
    f = torch.from_numpy(world.render(s))
    with torch.no_grad():
        return agent.encoder(torch.stack([f, f], 1), torch.zeros(len(s), 2))

def maps():
    zg = z_still(grid)
    return [(zg - z_still(np.array([gl]))).norm(dim=1).numpy().reshape(41, 41) for gl in GOALS]

when = sorted(set([0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 130, 170, 220, 280, 350, 430]
                  + list(range(500, 3001, 100))))
snaps = [(0, maps())]
log = agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False,
                  on_step=lambda t: snaps.append((t, maps())) if t in when else None)

fig, ax = plt.subplots(1, 4, figsize=(15, 4.2))
ims = []
for a, gl, m in zip(ax, GOALS, snaps[0][1]):
    ims.append(a.imshow(m / m.max(), origin="lower", extent=(0, 1, 0, 1), cmap="viridis", vmin=0, vmax=1))
    a.plot(*gl, "r*", ms=14, mec="w"); a.set_xticks([]); a.set_yticks([])
title = fig.suptitle("")
def draw(i):
    t, ms = snaps[i]
    for im, m in zip(ims, ms):
        im.set_data(m / m.max())               # each panel scaled to its own max: shape, not size
    mse = log["mse"][t - 1] if t else float("nan"); sg = log["sigreg"][t - 1] if t else float("nan")
    title.set_text(f"training step {t:5d}   |   mse {mse:.4f}   sigreg {sg:.4f}   (dark = looks close to the goal *)")
    return ims
FuncAnimation(fig, draw, frames=len(snaps)).save("out/map_forming.gif", writer=PillowWriter(fps=4))
fig2, ax2 = plt.subplots(4, 6, figsize=(15, 10))
pick = [0, 3, 7, 12, 19, len(snaps) - 1]
for c, i in enumerate(pick):
    t, ms = snaps[i]
    for r in range(4):
        ax2[r, c].imshow(ms[r] / ms[r].max(), origin="lower", extent=(0, 1, 0, 1), cmap="viridis")
        ax2[r, c].plot(*GOALS[r], "r*", ms=10, mec="w"); ax2[r, c].set_xticks([]); ax2[r, c].set_yticks([])
    ax2[0, c].set_title(f"step {t}")
plt.tight_layout(); fig2.savefig("out/map_forming_grid.png", dpi=70)
print("frames:", len(snaps), "steps:", [t for t, _ in snaps][:12], "...")
