"""Is the learned map folded? Latent distance from a goal ("there, still") to every
position on the table (also still). Needs out/agent.pt from run.py. Run: PYTHONPATH=. python experiments/point_mass/latent_map.py"""
import numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from jepa.worlds.point_mass import PointMassWorld
from jepa.models.encoders import Encoder

w = PointMassWorld(); enc = Encoder(w.res, 16)
enc.load_state_dict(torch.load("out/agent.pt")["encoder"]); enc.eval()

def z_still(xy):                                  # (n, 2) positions -> z of "there, standing still"
    s = np.hstack([xy, np.zeros_like(xy)]).astype(np.float32)
    f = torch.from_numpy(w.render(s))
    with torch.no_grad():
        return enc(torch.stack([f, f], 1), torch.zeros(len(s), 2))

print("latent distance between still dots (y = 0.5):")
for a, b in [(0.02, 0.98), (0.02, 0.50), (0.50, 0.98), (0.02, 0.10), (0.30, 0.70)]:
    z = z_still(np.array([[a, 0.5], [b, 0.5]]))
    print(f"  x={a:.2f} vs x={b:.2f}: {(z[0] - z[1]).norm():.2f}")

g = np.linspace(0, 1, 41); X, Y = np.meshgrid(g, g); grid = np.stack([X.ravel(), Y.ravel()], 1)
zg = z_still(grid)
goals = [(0.97, 0.66), (0.03, 0.37), (0.03, 0.12), (0.50, 0.50)]
fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
for a, gl in zip(ax, goals):
    d = (zg - z_still(np.array([gl]))).norm(dim=1).numpy().reshape(41, 41)
    im = a.imshow(d, origin="lower", extent=(0, 1, 0, 1), cmap="viridis")
    a.plot(*gl, "r*", ms=15, mec="w"); a.set_title(f"latent distance to goal {gl}")
    plt.colorbar(im, ax=a, fraction=0.046)
plt.tight_layout(); plt.savefig("out/latent_map.png", dpi=80)
