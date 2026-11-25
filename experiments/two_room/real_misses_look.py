"""Look (no rule), after E44: the 10 failures that end far from the goal (door not found,
moving through the door area, corner pins). The 48k agent (E43 cache), learned imagination,
replayed on all 200 tasks exactly as in E42/E43 (CEM 300, seed 0). For the chosen tasks, at
every push: the true state, the push, the planner's chosen 10-push plan as IMAGINED (z read out
to positions by a linear probe) and as it REALLY goes (true physics from the true state), and
the critic's value of the plan's imagined end vs of its real end (both re-encoded / scored).
Run one seed: PYTHONPATH=. python experiments/two_room/real_misses_look.py SEED   (out/real_misses_seedSEED.npz)
Plot:         PYTHONPATH=. python experiments/two_room/real_misses_look.py plot   -> out/real_misses_look.png"""
import sys, numpy as np, torch
from jepa.planning.cem import CEM
from experiments.two_room.two_room_r0 import TR, tr_start, tr_goal
from experiments.two_room.swap_failures_48k import build
from experiments.two_room.predictor_near_goal import probe

CASES = {(0, 182): "door", (1, 89): "door", (2, 79): "door", (2, 89): "door", (4, 42): "door",
         (2, 96): "moving", (3, 111): "moving", (0, 44): "corner", (0, 77): "corner", (4, 109): "corner"}


def run(seed):
    torch.set_num_threads(1)
    agent, critic = build(seed)
    read, _ = probe(agent)
    idx = np.array([t for (s, t) in CASES if s == seed])
    C = lambda z, g: critic(torch.cat([z, g], 1)).squeeze(1)
    planner = CEM(cost=C)
    torch.manual_seed(0)
    env = TR(); frames = env.reset(len(tr_start), start=tr_start)
    agent.reset(len(tr_start)); agent.receive_goal(env.render(tr_goal))
    phys = TR(seed=0)
    S, P, IMG, REAL = [], [], [], []
    with torch.no_grad():
        for _ in range(40):
            agent.observe(frames)
            s = env.true_state()
            push = planner(agent._z_now, agent._z_goal, agent.predictor, agent.low, agent.high)
            plan = planner.last_plan[idx]                          # (n, H, 2)
            z, st, im, re = agent._z_now[idx], s[idx].copy(), [], []
            for k in range(plan.shape[1]):
                z = agent.predictor(z, plan[:, k])
                for _ in range(phys.ticks_per_act):
                    st = phys.step(st, plan[:, k].numpy())
                im.append(read(z.numpy())); re.append(st[:, :2].copy())
            S.append(s[idx]); P.append(push[idx].numpy()); IMG.append(np.stack(im, 1)); REAL.append(np.stack(re, 1))
            agent.last_push = push
            frames = env.respond(push.numpy())
    S.append(env.true_state()[idx])
    np.savez(f"out/real_misses_seed{seed}.npz", idx=idx, states=np.stack(S, 1), pushes=np.stack(P, 1),
             imagined=np.stack(IMG, 1), real=np.stack(REAL, 1))


def plot():
    import matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    w = TR(seed=0)
    fig, ax = plt.subplots(2, 5, figsize=(22, 9.6)); ax = ax.ravel(); k = 0
    rows = []
    for seed in range(5):
        try:
            d = np.load(f"out/real_misses_seed{seed}.npz")
        except FileNotFoundError:
            continue
        for n, t in enumerate(d["idx"]):
            S, Pu, IM, RE = d["states"][n], d["pushes"][n], d["imagined"][n], d["real"][n]
            g = tr_goal[t, :2]
            a = ax[k]; k += 1
            a.add_patch(plt.Rectangle((0.5 - 1 / 31, 0), 2 / 31, 0.4, color="0.6"))
            a.add_patch(plt.Rectangle((0.5 - 1 / 31, 0.6), 2 / 31, 0.4, color="0.6"))
            a.plot(S[:, 0], S[:, 1], "k.-", lw=0.8, ms=3, label="path")
            for i in range(0, 40, 4):                               # every 4th push: plan imagined vs real
                a.plot(IM[i, :, 0], IM[i, :, 1], "r-", lw=0.7, alpha=0.6)
                a.plot(RE[i, :, 0], RE[i, :, 1], "c-", lw=0.7, alpha=0.6)
            a.plot(*S[0, :2], "go", ms=8); a.plot(*g, "rx", ms=12, mew=2.5)
            a.set_xlim(-0.02, 1.02); a.set_ylim(-0.02, 1.02); a.set_aspect("equal")
            e10 = np.linalg.norm(IM[:, -1] - RE[:, -1], axis=1)
            a.set_title(f"seed {seed} task {t} ({CASES[(seed, int(t))]})\n10-push plan end: imagined vs real "
                        f"{e10.mean():.2f} mean, {e10.max():.2f} max", fontsize=9)
            rows.append((seed, int(t), CASES[(seed, int(t))], e10))
    ax[0].plot([], [], "r-", label="plan, imagined"); ax[0].plot([], [], "c-", label="plan, real"); ax[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("The 10 far misses of the 48k agent: path (black), every 4th push the chosen 10-push plan as imagined "
                 "(red) and as it really goes (cyan); green = start, x = goal", fontsize=11)
    fig.tight_layout(); fig.savefig("out/real_misses_look.png", dpi=90)
    for s, t, kind, e10 in rows:
        print(f"seed {s} task {t:3d} {kind:6s}: imagined-vs-real plan end, by push quarter: "
              + " ".join(f"{e10[q * 10:(q + 1) * 10].mean():.2f}" for q in range(4)))
    print("saved out/real_misses_look.png")


if __name__ == "__main__":
    plot() if sys.argv[1] == "plot" else run(int(sys.argv[1]))
