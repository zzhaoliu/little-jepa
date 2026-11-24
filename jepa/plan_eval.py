"""Push-T planning evaluation, LeWM / DINO-WM protocol (2026-11-23).

Tasks: start and goal from the same held-out trajectory, the goal 25 moves after the start. Only
tasks where doing nothing fails are kept (start not already a success). Budget: 50 moves.
Planner (MPC + CEM, no critic): from (z_{t-1}, z_t, a_{t-1}), sample 300 move sequences of 25
moves, imagine them with the predictor, cost = ||z^_{t+25} - z_goal||^2 (the last imagined latent
vs E(o_goal), as LeWM), keep the best 30, refit mean and spread, 30 rounds. Execute the first 5
moves of the best mean, then replan.
Success (DINO-WM's test): |(pusher xy, T xy) - goal's| < 20 u and T angle within 20 degrees, checked
after every move (latched, as DINO-WM's MPC) and at the end. Also the T-only test (the learner's
"goal is a set": T xy within 20 u and angle within 20 degrees, pusher anywhere).
Notation: moves are world moves / 100, each part in [-1, 1].
"""
import numpy as np
import torch
from jepa.push_t import PushTWorld, dino_wm_success
from jepa.push_t_data import explore, MOVE_SCALE

GOAL_GAP, BUDGET, HORIZON, EXEC = 25, 50, 25, 5


def make_tasks(n=50, seed=4242, back=5):
    """-> dict(start (n, 7), goal (n, 7), prev_moves (n, back, 2) = the moves before the start,
    start_frames (n, back+1, C, H, W) = the frames from `back` moves before the start up to it,
    goal_frame (n, C, H, W) uint8). From exploration trajectories of a held-out seed; only tasks
    where the start is not already a success. `back` = 5 so frameskip-5 models get their history."""
    d = explore(PushTWorld(seed=seed), 4 * n, length=GOAL_GAP + back + 6, seed=seed)
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ["start", "goal", "prev_moves", "goal_frame", "start_frames"]}
    for e in rng.permutation(len(d["states"])):
        t = int(rng.integers(back, back + 6))
        s, g = d["states"][e, t], d["states"][e, t + GOAL_GAP]
        if dino_wm_success(s[None], g[None])[0]:
            continue
        out["start"].append(s); out["goal"].append(g); out["prev_moves"].append(d["actions"][e, t - back:t])
        out["goal_frame"].append(d["frames"][e, t + GOAL_GAP]); out["start_frames"].append(d["frames"][e, t - back:t + 1])
        if len(out["start"]) == n:
            break
    return {k: np.stack(v) for k, v in out.items()}


def t_only_success(state, goal):
    s, g = np.asarray(state), np.asarray(goal)
    pos = np.linalg.norm(s[:, 4:6] - g[:, 4:6], axis=1)
    da = np.abs(s[:, 6] - g[:, 6]) % (2 * np.pi)
    return (pos < 20) & (np.minimum(da, 2 * np.pi - da) < np.pi / 9)


@torch.no_grad()
def cem(wm, z_prev, z, a_prev, z_goal, samples=300, elites=30, rounds=30, horizon=HORIZON):
    """Batched over N tasks; horizon in MOVES. A frameskip-fs model plans horizon/fs blocks of fs
    moves (2 fs numbers each). -> best mean plan (N, horizon/fs, 2 fs) in [-1, 1]."""
    fs = getattr(wm, "fs", 1)
    N, dev, Hb, A = z.shape[0], z.device, horizon // fs, 2 * fs
    mu = torch.zeros(N, Hb, A, device=dev); sd = torch.ones(N, Hb, A, device=dev)
    rep = lambda x: x.repeat_interleave(samples, 0)
    zp0, z0, ap0, g = rep(z_prev), rep(z), rep(a_prev), rep(z_goal)
    for _ in range(rounds):
        acts = (mu[:, None] + sd[:, None] * torch.randn(N, samples, Hb, A, device=dev)).clamp(-1, 1)
        a = acts.reshape(N * samples, Hb, A)
        roll = wm.rollout(zp0, z0, torch.cat([ap0[:, None], a], 1))     # (N*S, Hb, D)
        cost = ((roll[:, -1] - g) ** 2).sum(1).view(N, samples)
        best = cost.topk(elites, dim=1, largest=False).indices
        el = acts[torch.arange(N)[:, None], best]
        mu, sd = el.mean(1), el.std(1).clamp(min=0.05)
    return mu


@torch.no_grad()
def evaluate(wm, tasks, seed=0, verbose=True):
    """Run MPC + CEM on all tasks at once. -> dict(success_latched, success_end, t_only_latched, ...)."""
    torch.manual_seed(seed)
    wm.enc.eval(); wm.pred.eval()
    fs = getattr(wm, "fs", 1)
    dev = next(wm.enc.parameters()).device
    T = lambda x: torch.from_numpy(np.asarray(x, np.float32)).to(dev)
    world = PushTWorld(seed=0)
    n = len(tasks["start"])
    world.reset(n, start=tasks["start"])
    from jepa.push_t import _set
    for (space, pusher, tee), s in zip(world._bodies, tasks["start"]):    # exactly at the start state
        _set(pusher, tee, s)
    frame = T(world.render(world.true_state()))
    z_goal = wm.enc(T(tasks["goal_frame"] / 255.0))
    z_prev = wm.enc(T(tasks["start_frames"][:, -1 - fs] / 255.0))          # the frame fs moves back
    a_prev = T(tasks["prev_moves"][:, -fs:].reshape(n, 2 * fs) / MOVE_SCALE)
    hit, hit_t = np.zeros(n, bool), np.zeros(n, bool)
    for k in range(0, BUDGET, EXEC):
        plan = cem(wm, z_prev, wm.enc(frame), a_prev, z_goal)
        for b in range(max(EXEC // fs, 1)):
            block, f0 = plan[:, b], frame
            for j in range(fs):
                frames = world.respond(block[:, 2 * j:2 * j + 2].cpu().numpy() * MOVE_SCALE)
                frame = T(frames[:, 1])
                s = world.true_state()
                hit |= dino_wm_success(s, tasks["goal"]); hit_t |= t_only_success(s, tasks["goal"])
            z_prev, a_prev = wm.enc(f0), block
        if verbose:
            print(f"  after {k + EXEC} moves: success so far {hit.mean():.0%} (T only {hit_t.mean():.0%})", flush=True)
    s = world.true_state()
    g = tasks["goal"]
    dT = np.linalg.norm(s[:, 4:6] - g[:, 4:6], axis=1)
    da = np.degrees(np.abs(np.angle(np.exp(1j * (s[:, 6] - g[:, 6])))))
    return dict(success_latched=float(hit.mean()), success_end=float(dino_wm_success(s, g).mean()),
                t_only_latched=float(hit_t.mean()), t_only_end=float(t_only_success(s, g).mean()),
                final_T_dist=float(np.median(dT)), final_angle_err=float(np.median(da)))
