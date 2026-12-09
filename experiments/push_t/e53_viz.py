"""E53 item 13 (2026-12-09, the learner: "text and numbers are abstract; show what success looks like, how we and LeWM do,
and how far off we are"). Pictures from recorded runs, no training:
  out/e53_viz_ours.npz   our planner, all 50 tasks, true state after every move (bring-up 30k, E53 100k)
  out/e53_viz_lewm.npz   LeWM's 630 recorded runs (E51 'control' set: 210 tasks x 3 seeds), states in our order
D(s, g) = max(|(pusher, T position) - goal's| / 20 u, T angle error / 20 deg); success = D < 1 at any move (DINO-WM, LeWM).
Run: PYTHONPATH=. .venv/bin/python experiments/push_t/e53_viz.py  -> out/e53_viz_1_success.png, _2_runs.png, _3_closeness.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Rectangle
from jepa.worlds.push_t import tee_polygons, PushTWorld

LEWM, OURS, BRING, GOAL, INK, INK2 = "#257de0", "#f47230", "#00b894", "#008a17", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def parts(s, g):
    pos = np.linalg.norm(np.concatenate([s[..., 0:2] - g[..., 0:2], s[..., 4:6] - g[..., 4:6]], -1), axis=-1)
    ang = np.degrees(np.abs(np.angle(np.exp(1j * (s[..., 6] - g[..., 6])))))
    return pos, ang


def D(s, g):
    p, a = parts(s, g); return np.maximum(p / 20, a / 20)


def draw_tee(ax, state, color, fill=False, lw=1.5, ls="-", alpha=1.0, z=2):
    for poly in tee_polygons(np.asarray(state)[None]):
        ax.add_patch(Polygon(poly[0], closed=True, fill=fill, facecolor=color if fill else "none", edgecolor=color,
                             lw=lw, ls=ls, alpha=alpha, zorder=z))


def draw_pusher(ax, state, color, ls="-", z=3):
    ax.add_patch(Circle(state[:2], 15, fill=False, edgecolor=color, lw=1.5, ls=ls, zorder=z))


def table(ax, title):
    ax.set_xlim(0, 512); ax.set_ylim(512, 0); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.add_patch(Rectangle((0, 0), 512, 512, fill=False, edgecolor="#cccccc", lw=1)); ax.set_title(title, fontsize=9, color=INK)


O, L = np.load("out/e53_viz_ours.npz"), np.load("out/e53_viz_lewm.npz")
g_o, s_o, b_o = O["goal"], O["e53_100k"], O["bringup"]                      # (50, 7), (50, 51, 7)
g_l, s_l = L["goal"], L["state"]                                            # (630, 7), (630, 51, 7) with NaN after the end
D_o, D_b = D(s_o, g_o[:, None]), D(b_o, g_o[:, None])
D_l = D(s_l, g_l[:, None])
best_o, best_b, best_l = D_o.min(1), D_b.min(1), np.nanmin(D_l, 1)
start_o, start_l = D_o[:, 0], D_l[:, 0]

# ---------- figure 1: what success looks like, and what 64 px can show ----------
f, ax = plt.subplots(1, 3, figsize=(13, 4.6))
g = g_o[np.argsort(start_o)[len(start_o) // 2]].copy()
table(ax[0], "Success = pusher + T within 20 u AND angle within 20°\n(zoomed; the T bar is 120 u long)")
draw_tee(ax[0], g, GOAL, fill=True, alpha=0.25); draw_tee(ax[0], g, GOAL, lw=2); draw_pusher(ax[0], g, GOAL)
near = g.copy(); near[4] += 14; near[5] += 14; near[6] += np.radians(19)          # 19.8 u and 19 deg off: still a success
far = g.copy(); far[4] += 28; far[6] += np.radians(9)                              # 28 u off: our median T error (E53)
draw_tee(ax[0], near, INK, lw=1.2, ls="--"); draw_tee(ax[0], far, OURS, lw=1.5, ls=":")
ax_notes = ["green: goal   black dashed: 19.8 u + 19° off = still a success\norange dotted: 28 u off = our latent's median T error",
            "the success margin (20 u) is 2.5 pixels here", "the success margin (20 u) is 8.7 pixels here"]
for k, (res, name) in enumerate([(64, "what our encoder sees: 64 x 64 px (1 px = 8 u)"), (224, "what LeWM's encoder sees: 224 px (1 px = 2.3 u)")]):
    img = PushTWorld(seed=0, res=res).render(np.stack([g, near]))                  # (2, 3, res, res), our renderer at that size
    a = ax[k + 1]; a.imshow(img[0].transpose(1, 2, 0), extent=(0, 512, 512, 0), alpha=0.85, interpolation="nearest")
    for poly in tee_polygons(near[None]):
        a.add_patch(Polygon(poly[0], closed=True, fill=False, edgecolor=INK, lw=1.2, ls="--"))
    a.set_xlim(0, 512); a.set_ylim(512, 0); a.set_xticks([]); a.set_yticks([]); a.set_title(name + "\n(zoomed: 280 x 280 u of the 512 u table)", fontsize=9, color=INK)
cx, cy = g[4], g[5]
for p_ in list(ax[0].patches):
    if isinstance(p_, Rectangle): p_.remove()
for a in ax:
    a.set_xlim(cx - 140, cx + 140); a.set_ylim(cy + 140, cy - 140)
for a, t in zip(ax, ax_notes):
    a.text(cx - 135, cy + 132, t, fontsize=8, color=INK, backgroundcolor="white")
f.tight_layout(); f.savefig("out/e53_viz_1_success.png", dpi=130); plt.close(f)

# ---------- figure 2: runs, ours vs LeWM ----------
f, ax = plt.subplots(2, 6, figsize=(16, 6))
def show(a, s, gl, title, color):
    table(a, title)
    draw_tee(a, gl, GOAL, fill=True, alpha=0.25); draw_tee(a, gl, GOAL, lw=2); draw_pusher(a, gl, GOAL)
    ok = ~np.isnan(s[:, 0]); s = s[ok]
    draw_tee(a, s[0], "#999999", lw=1.0, ls="--")
    a.plot(s[:, 4], s[:, 5], color=color, lw=1.0, alpha=0.6)
    a.plot(s[:, 0], s[:, 1], color=INK2, lw=0.6, alpha=0.5)
    k = int(np.argmin(D(s, gl))); draw_tee(a, s[k], color, lw=2); draw_pusher(a, s[k], color)
pick = np.argsort(start_o)[np.linspace(5, 44, 6).astype(int)]                        # easy -> hard by start distance
for j, t in enumerate(pick):
    show(ax[0, j], s_o[t], g_o[t], f"ours (E53 100k), task {t}\nstart D {start_o[t]:.1f} -> closest D {best_o[t]:.1f}", OURS)
s0 = L["seed"] == 0; idx = np.where(s0)[0]; pick_l = idx[np.argsort(start_l[idx])[np.linspace(20, 190, 6).astype(int)]]
for j, t in enumerate(pick_l):
    show(ax[1, j], s_l[t], g_l[t], f"LeWM, task {L['task'][t]}\nstart D {start_l[t]:.1f} -> closest D {best_l[t]:.1f}", LEWM)
f.suptitle("Green: goal. Grey dashed: start. Coloured T: the closest the run got (D < 1 = success). Thin lines: T path (coloured), "
           "pusher path (grey).", fontsize=10, color=INK)
f.tight_layout(); f.savefig("out/e53_viz_2_runs.png", dpi=110); plt.close(f)

# ---------- figure 3: how close, all runs ----------
f, ax = plt.subplots(1, 3, figsize=(15, 4.6))
def ecdf(a, x, label, color, ls="-"):
    x = np.sort(x); a.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, lw=2, ls=ls, label=label)
for x, lab, c in [(best_l, f"LeWM (630 runs): {np.mean(best_l < 1):.0%} reach D < 1", LEWM),
                  (best_o, f"ours E53 100k (50 tasks): {np.mean(best_o < 1):.0%}", OURS),
                  (best_b, f"ours bring-up (50 tasks): {np.mean(best_b < 1):.0%}", BRING)]:
    ecdf(ax[0], x, lab, c)
ecdf(ax[0], start_l, "LeWM tasks at the start", LEWM, ":"); ecdf(ax[0], start_o, "our tasks at the start", OURS, ":")
ax[0].axvline(1, color=INK, lw=1); ax[0].text(1.06, 0.55, "success line\nD = 1", fontsize=8, color=INK)
ax[0].set_xscale("log"); ax[0].set_xlim(0.2, 40); ax[0].set_xlabel("D = max(position error / 20 u, angle error / 20°), log scale")
ax[0].set_ylabel("share of runs with D at most x"); ax[0].legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
ax[0].set_title("Closest approach (solid) vs start (dotted)", fontsize=10)
for a, (s, gl, name, c) in zip(ax[1:], [(s_o, g_o, "ours E53 100k: closest approach of each task", OURS),
                                        (s_l, g_l, "LeWM: closest approach of each run", LEWM)]):
    Dd = D(s, gl[:, None]); k = np.nanargmin(Dd, 1); sb = s[np.arange(len(s)), k]
    p, an = parts(sb, gl)
    a.add_patch(Rectangle((0, 0), 20, 20, facecolor="#e6f4ea", edgecolor=GOAL, lw=1.5, zorder=0))
    a.text(1, 21, "success box", fontsize=8, color=GOAL)
    a.scatter(np.clip(p, 0, 199), np.clip(an, 0, 89), s=14, color=c, edgecolor="white", lw=0.5, alpha=0.8)
    a.set_xlim(0, 200); a.set_ylim(0, 90); a.set_xlabel("position error at closest approach (pusher + T, u)")
    a.set_ylabel("T angle error (deg)"); a.set_title(name, fontsize=10)
    a.text(198, 87, f"median position {np.median(p):.0f} u, angle {np.median(an):.0f}°", ha="right", va="top", fontsize=8, color=INK)
f.tight_layout(); f.subplots_adjust(bottom=0.27); f.savefig("out/e53_viz_3_closeness.png", dpi=130); plt.close(f)
print("RES ours E53: start D median %.1f, closest D median %.2f, share < 1: %.2f, < 1.5: %.2f, < 2: %.2f" % (
    np.median(start_o), np.median(best_o), np.mean(best_o < 1), np.mean(best_o < 1.5), np.mean(best_o < 2)))
print("RES bring-up: closest D median %.2f, share < 1.5: %.2f, < 2: %.2f" % (np.median(best_b), np.mean(best_b < 1.5), np.mean(best_b < 2)))
print("RES LeWM: start D median %.1f, closest D median %.2f, share < 1: %.2f, < 1.5: %.2f, < 2: %.2f" % (
    np.median(start_l), np.median(best_l), np.mean(best_l < 1), np.mean(best_l < 1.5), np.mean(best_l < 2)))

for lo, hi in [(0, 5), (5, 10), (10, 15), (15, 40)]:
    mo, ml = (start_o >= lo) & (start_o < hi), (start_l >= lo) & (start_l < hi)
    print(f"RES start D {lo}-{hi}: ours n {mo.sum():2d} success {np.mean(best_o[mo] < 1) if mo.any() else float('nan'):.2f} median closest "
          f"{np.median(best_o[mo]) if mo.any() else float('nan'):.1f} | LeWM n {ml.sum():3d} success {np.mean(best_l[ml] < 1) if ml.any() else float('nan'):.2f} "
          f"median closest {np.median(best_l[ml]) if ml.any() else float('nan'):.2f}")

# ---------- the episode player (jepa/tools/viewer.py; added 2026-12-09 after the learner pointed out it exists) ----------
from jepa.tools.viewer import write_episodes
w64 = PushTWorld(seed=0)
eps = []
for t in pick:
    eps.append(dict(states=s_o[t], goal=g_o[t], frames=w64.render(s_o[t]),
                    name=f"ours E53 100k, task {t}: start D {start_o[t]:.1f}, closest D {best_o[t]:.1f}"))
for t in pick:
    eps.append(dict(states=b_o[t], goal=g_o[t], frames=w64.render(b_o[t]),
                    name=f"ours bring-up, task {t}: start D {start_o[t]:.1f}, closest D {best_b[t]:.1f}"))
for t in pick_l:
    s = s_l[t][~np.isnan(s_l[t][:, 0])]
    eps.append(dict(states=s, goal=g_l[t], frames=w64.render(s),
                    name=f"LeWM, task {L['task'][t]}: start D {start_l[t]:.1f}, closest D {best_l[t]:.1f} (view: our 64 px render)"))
print("RES viewer:", write_episodes("out/e53_viewer.html", eps, "E53 item 13: ours vs LeWM, one move per frame"))
