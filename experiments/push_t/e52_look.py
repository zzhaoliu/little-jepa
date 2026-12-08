"""E52, before training: look at both datasets (2026-12-08). Run: PYTHONPATH=. .venv/bin/python experiments/push_t/e52_look.py
-> out/e52/look_frames.png, out/e52/look_angles.png, printed stats (frames, angle changes, tensors going into the model)."""
import numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from jepa.worlds.push_t import PushTWorld
from jepa.data.push_t import windows, split_episodes

rng = np.random.default_rng(0)
L = dict(np.load("out/cache/pusht/lewm_train_30k.npz")); O = dict(np.load("out/cache/pusht/explore_s0.npz"))
li = np.sort(rng.choice(len(L["frames"]), 8, replace=False)); oe, ot = rng.integers(600, size=8), rng.integers(51, size=8)
ours = O["frames"][oe, ot]; ren = np.round(PushTWorld(res=64).render(L["states"][li]) * 255).astype(np.uint8)
fig, ax = plt.subplots(3, 8, figsize=(16, 6.6))
for j in range(8):
    for r, (img, lab) in enumerate(((L["frames"][li[j]], "LeWM frame, 224 -> 64"), (ours[j], "ours (explore)"), (ren[j], "our renderer, LeWM's state"))):
        ax[r, j].imshow(img.transpose(1, 2, 0)); ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
        if j == 0: ax[r, j].set_ylabel(lab, fontsize=9)
    ax[0, j].set_title(f"angle {np.degrees(L['states'][li[j], 6]) % 360:.0f} deg", fontsize=8)
fig.tight_layout(); fig.savefig("out/e52/look_frames.png", dpi=90)
d = np.abs(L["frames"][li].astype(float) - ren.astype(float)).mean((1, 2, 3))
print("RES LeWM frame vs our renderer on the same state, mean |pixel difference| (0-255):", d.round(1), "| a blank-vs-frame reference:",
      np.abs(L["frames"][li].astype(float) - 255).mean().round(1))

def per_episode(states, lengths):
    a, T, f0 = [], [], 0
    for n in lengths:
        s = states[f0:f0 + n]; f0 += n
        a.append(np.degrees(np.abs(np.angle(np.exp(1j * np.diff(s[:, 6])))))); T.append(np.linalg.norm(np.diff(s[:, 4:6], axis=0), axis=1))
    return np.concatenate(a), np.concatenate(T)
da_l, dT_l = per_episode(L["states"], L["length"])
s = O["states"]; da_o = np.degrees(np.abs(np.angle(np.exp(1j * np.diff(s[:, :, 6], axis=1))))).ravel(); dT_o = np.linalg.norm(np.diff(s[:, :, 4:6], axis=1), axis=2).ravel()
for nm, da, dT in (("LeWM", da_l, dT_l), ("ours", da_o, dT_o)):
    print(f"RES {nm}: consecutive frame pairs {len(da)} | angle changes > 0.1 deg in {100 * np.mean(da > .1):.0f}%, > 1 deg {100 * np.mean(da > 1):.0f}%, > 5 deg {100 * np.mean(da > 5):.1f}% "
          f"| when > 0.1: median {np.median(da[da > .1]):.1f} deg, 90% {np.percentile(da[da > .1], 90):.1f} | T moves > 0.5 u in {100 * np.mean(dT > .5):.0f}% "
          f"| total turning per 50 moves {50 * da.mean():.0f} deg")
aL, aO = np.degrees(L["states"][:, 6]) % 360, np.degrees(s[:, :, 6].ravel()) % 360
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); b = np.arange(0, 361, 10)
ax[0].hist(aL, b, density=True, histtype="step", lw=2, label=f"LeWM ({len(aL)} frames)"); ax[0].hist(aO, b, density=True, histtype="step", lw=2, label=f"ours ({len(aO)} frames)")
ax[0].set_title("T angle (deg, mod 360)"); ax[0].legend(fontsize=8)
bb = np.r_[0, np.logspace(-2, 2, 30)]
for nm, da in (("LeWM", da_l), ("ours", da_o)): ax[1].hist(np.clip(da.astype(float), 1.01e-2, 99), np.logspace(-2, 2, 30), histtype="step", lw=2, label=f"{nm}: unchanged (< 0.01 deg) {100 * np.mean(da < 1e-2):.0f}%")
ax[1].set_xscale("log"); ax[1].set_title("|angle change| between consecutive frames (deg; unchanged shown at 0.01)"); ax[1].legend(fontsize=8)
for nm, x in (("LeWM", aL), ("ours", aO)):
    h = np.histogram(x, b)[0]; print(f"RES {nm} angle coverage: share of 10-deg bins with any frame {np.mean(h > 0):.0%}, largest bin {h.max() / h.sum():.1%} of frames, smallest {h.min() / h.sum():.2%}")

fig.tight_layout(); fig.savefig("out/e52/look_angles.png", dpi=90)
# tensors going into the model (same windows() for both)
for nm, data in (("ours", O), ("LeWM", split_episodes(L))):
    f, m = next(windows(data, 256, rng=np.random.default_rng(0)))
    print(f"RES into WorldModel.step, {nm}: frames {f.shape} {f.dtype} range [{f.min():.3f}, {f.max():.3f}] mean {f.mean():.3f} | moves {m.shape} {m.dtype} "
          f"range [{m.min():.2f}, {m.max():.2f}], |move| median {np.median(np.linalg.norm(m, axis=-1)):.2f}, share with a part > 1: {100 * np.mean(np.abs(m) > 1):.1f}%")
