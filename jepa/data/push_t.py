"""Push-T data: object-directed exploration (round 0) and a coverage check.

Decided 2026-11-21 (docs/worlds/PUSH-T.md, section 9): biased exploration first, then play.
Why biased: a pusher wandering at random rarely touches the T, and a world model trained on
that learns "the T never moves".

The explorer, per episode, alternates segments (vectorised over episodes):
  FREE  1-5 random relative moves (uniform in the action box): approaches, misses, free motion.
  POKE  pick a random point on the T's outline (uniform over its length) and its outward normal;
        APPROACH a point just outside it (up to 8 moves, noisy), then PUSH 1-4 moves inward,
        in a direction within +-30 degrees of the inward normal, 20-100 px each.
  Each new segment is POKE with probability p_poke (default 0.5).
It looks at the TRUE T pose to choose contact points: privileged, like a rough object detector
on a real robot. Contact side, direction and depth are all random, so no single way of pushing
dominates the data.

Data = whole trajectories (frames stored once, uint8): records are windows cut at training time.
"""
import numpy as np
from jepa.worlds.push_t import PushTWorld, RADIUS, REL

# the T's outline in its own frame (bar at the bottom, stem up): edges as (start, end, outward normal)
_OUT = [(-60, 0), (60, 0), (60, 30), (15, 30), (15, 120), (-15, 120), (-15, 30), (-60, 30)]
EDGES = []
for i in range(len(_OUT)):
    a, b = np.array(_OUT[i], float), np.array(_OUT[(i + 1) % len(_OUT)], float)
    d = (b - a) / np.linalg.norm(b - a)
    EDGES.append((a, b, np.array([d[1], -d[0]])))             # outline runs counter-clockwise -> right normal points out
EDGE_LEN = np.array([np.linalg.norm(b - a) for a, b, _ in EDGES])


def outline_point(rng, tee_pose):
    """tee_pose (3,) x, y, angle -> (world point, outward normal, edge index) on the T's outline."""
    k = rng.choice(len(EDGES), p=EDGE_LEN / EDGE_LEN.sum())
    a, b, n = EDGES[k]
    p = a + rng.uniform() * (b - a)
    c, s = np.cos(tee_pose[2]), np.sin(tee_pose[2])
    R = np.array([[c, -s], [s, c]])
    return tee_pose[:2] + R @ p, R @ n, k


def explore(world, n_episodes, length=50, p_poke=0.5, seed=0):
    """-> dict(states (E, L+1, 7), actions (E, L, 2), frames uint8 (E, L+1, C, res, res),
    edge (E, L) = outline edge being poked (-1 = free), phase (E, L): 0 free, 1 approach, 2 push)."""
    rng = np.random.default_rng(seed)
    frames = world.reset(n_episodes)
    E, L = n_episodes, length
    S = np.empty((E, L + 1, 7)); A = np.empty((E, L, 2))
    F = np.empty((E, L + 1, world.channels, world.res, world.res), np.uint8)
    edge = np.full((E, L), -1); phase = np.zeros((E, L), int)
    S[:, 0] = world.true_state(); F[:, 0] = np.round(frames[:, 1] * 255)
    # per-episode segment state
    mode = np.zeros(E, int); left = np.zeros(E, int); goal = np.zeros((E, 2)); push_dir = np.zeros((E, 2)); k_edge = np.full(E, -1)
    for t in range(L):
        s = S[:, t]
        a = np.zeros((E, 2))
        for e in range(E):
            if left[e] == 0:                                   # new segment
                if rng.random() < p_poke:
                    p, n, k = outline_point(rng, s[e, 4:7])
                    goal[e] = p + n * (RADIUS + rng.uniform(5, 25))
                    ang = rng.uniform(-np.pi / 6, np.pi / 6)
                    c, si = np.cos(ang), np.sin(ang)
                    push_dir[e] = -np.array([c * n[0] - si * n[1], si * n[0] + c * n[1]])
                    mode[e], left[e], k_edge[e] = 1, 8, k
                else:
                    mode[e], left[e], k_edge[e] = 0, rng.integers(1, 6), -1
            if mode[e] == 0:
                a[e] = rng.uniform(-REL, REL, 2)
            elif mode[e] == 1:                                 # approach
                a[e] = np.clip(goal[e] - s[e, :2], -REL, REL) + rng.normal(0, 5, 2)
                if np.linalg.norm(goal[e] - s[e, :2]) < 12 or left[e] == 1:
                    mode[e], left[e] = 2, rng.integers(1, 5) + 1   # +1: the decrement below
            else:                                              # push
                a[e] = push_dir[e] * rng.uniform(20, REL)
            edge[e, t], phase[e, t] = (k_edge[e] if mode[e] else -1), mode[e]
            left[e] -= 1
        a = np.clip(a, world.action_low, world.action_high)    # store the move the world applies
        frames = world.respond(a)
        A[:, t] = a; S[:, t + 1] = world.true_state(); F[:, t + 1] = np.round(frames[:, 1] * 255)
    return dict(states=S, actions=A, frames=F, edge=edge, phase=phase)


def coverage_report(d):
    """Is the data fit to train on? Share of moves that move the T, how far, from which side,
    and how spread out the T and the pusher are. -> (text, numbers)."""
    S, A = d["states"], d["actions"]
    dpos = np.linalg.norm(S[:, 1:, 4:6] - S[:, :-1, 4:6], axis=-1)
    dang = np.abs(np.angle(np.exp(1j * (S[:, 1:, 6] - S[:, :-1, 6]))))
    moved = (dpos > 0.5) | (dang > 0.01)
    lines = [f"records (transitions): {moved.size}",
             f"T moved in {moved.mean():.1%} of moves (> 0.5 px or > 0.6 deg)",
             f"  when moved: shift median {np.median(dpos[moved]):.1f} px (90th pct {np.percentile(dpos[moved], 90):.1f}), "
             f"turn median {np.degrees(np.median(dang[moved])):.1f} deg (90th pct {np.degrees(np.percentile(dang[moved], 90)):.1f})",
             f"phases: free {np.mean(d['phase'] == 0):.0%}, approach {np.mean(d['phase'] == 1):.0%}, push {np.mean(d['phase'] == 2):.0%}"]
    pushed = d["phase"] == 2
    if pushed.any():
        hit = moved & pushed
        by = [hit[d["edge"] == k].mean() if (d["edge"] == k).any() else np.nan for k in range(len(EDGES))]
        lines.append("T moved during pushes, by outline edge (bottom, right, top-right, stem right, stem top, stem left, top-left, left): "
                     + " ".join(f"{x:.0%}" for x in by))
    total = np.linalg.norm(S[:, -1, 4:6] - S[:, 0, 4:6], axis=-1)
    lines.append(f"T displacement over a whole episode: median {np.median(total):.0f} px, 90th pct {np.percentile(total, 90):.0f} px")
    h_t, _, _ = np.histogram2d(S[..., 4].ravel(), S[..., 5].ravel(), bins=8, range=[[0, 512], [0, 512]])
    h_p, _, _ = np.histogram2d(S[..., 0].ravel(), S[..., 1].ravel(), bins=8, range=[[0, 512], [0, 512]])
    lines.append(f"8x8 table cells visited: T {np.mean(h_t > 0):.0%}, pusher {np.mean(h_p > 0):.0%}; "
                 f"T angle spread: {np.histogram(np.mod(S[..., 6], 2 * np.pi), 8, (0, 2 * np.pi))[0].min() / S[..., 6].size * 8:.2f} "
                 f"(min bin / uniform)")
    return "\n".join(lines), dict(moved=float(moved.mean()))


MOVE_SCALE = 100.0                                           # the agent sees moves / 100: each part in [-1, 1]


def windows(data, batch_size, P=2, rng=None):
    """Endless batches of records cut from trajectories: P+1 consecutive frames and the P moves
    between them. -> (frames float32 (B, P+1, C, H, W) in [0, 1], moves (B, P, 2) / MOVE_SCALE).
    data: dict with frames uint8 (E, L+1, C, H, W) and actions (E, L, 2) (one dict or a list)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    parts = data if isinstance(data, list) else [data]
    sizes = np.array([d["actions"].shape[0] * (d["actions"].shape[1] - P + 1) for d in parts], float)
    while True:
        frames, moves = [], []
        for k in rng.choice(len(parts), batch_size, p=sizes / sizes.sum()):
            d = parts[k]
            e = rng.integers(d["actions"].shape[0]); t = rng.integers(d["actions"].shape[1] - P + 1)
            frames.append(d["frames"][e, t:t + P + 1]); moves.append(d["actions"][e, t:t + P])
        yield (np.stack(frames).astype(np.float32) / 255.0, np.stack(moves).astype(np.float32) / MOVE_SCALE)


def windows_seq(data, batch_size, n_frames=4, fs=5, rng=None):
    """LeWM's windows (E53 cheap half): n_frames frames fs moves apart, o_t, o_{t+fs}, ..., and n_frames - 1 move blocks, block i
    = the fs moves after frame i, concatenated (2 fs numbers). -> (frames float32 (B, n_frames, C, H, W) in [0, 1],
    moves (B, n_frames - 1, 2 fs) / MOVE_SCALE). data: one dict or a list, as windows()."""
    rng = rng if rng is not None else np.random.default_rng(0)
    parts = data if isinstance(data, list) else [data]
    span = (n_frames - 1) * fs
    sizes = np.array([d["actions"].shape[0] * max(d["actions"].shape[1] - span + 1, 0) for d in parts], float)
    while True:
        frames, moves = [], []
        for k in rng.choice(len(parts), batch_size, p=sizes / sizes.sum()):
            d = parts[k]
            e = rng.integers(d["actions"].shape[0]); t = rng.integers(d["actions"].shape[1] - span + 1)
            frames.append(d["frames"][e, t:t + span + 1:fs]); moves.append(d["actions"][e, t:t + span].reshape(n_frames - 1, 2 * fs))
        yield (np.stack(frames).astype(np.float32) / 255.0, np.stack(moves).astype(np.float32) / MOVE_SCALE)


def prefetch(batches, depth=2):
    """Run a batch generator in a background thread (2026-12-08, speed): the next batch is cut while the GPU trains on
    this one. Same batches in the same order."""
    import queue, threading
    q = queue.Queue(depth)
    threading.Thread(target=lambda: [q.put(b) for b in batches], daemon=True).start()
    while True:
        yield q.get()


def split_episodes(d):
    """Flat episodes (E52: LeWM's data, variable length; out/cache/pusht/lewm_*.npz) -> a list of one-episode dicts that
    windows() takes. d: frames uint8 (N, C, H, W), actions (N - E, 2) in world units, length (E,) frames per episode.
    Episode i has length[i] frames and length[i] - 1 moves."""
    out, f0, a0 = [], 0, 0
    for n in np.asarray(d["length"]):
        out.append(dict(frames=d["frames"][None, f0:f0 + n], actions=d["actions"][None, a0:a0 + n - 1]))
        f0, a0 = f0 + n, a0 + n - 1
    assert f0 == len(d["frames"]) and a0 == len(d["actions"])
    return out


def windows_fs(data, batch_size, fs=5, rng=None):
    """windows() with frameskip: frames o_{t-fs}, o_t, o_{t+fs} and moves as two blocks
    (a_{t-fs}..a_{t-1}), (a_t..a_{t+fs-1}), each block fs moves concatenated (2 fs numbers).
    -> (frames float32 (B, 3, C, H, W), moves (B, 2, 2 fs) / MOVE_SCALE)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    parts = data if isinstance(data, list) else [data]
    sizes = np.array([d["actions"].shape[0] * (d["actions"].shape[1] - 2 * fs + 1) for d in parts], float)
    while True:
        frames, moves = [], []
        for k in rng.choice(len(parts), batch_size, p=sizes / sizes.sum()):
            d = parts[k]
            e = rng.integers(d["actions"].shape[0]); t = rng.integers(fs, d["actions"].shape[1] - fs + 1)
            frames.append(d["frames"][e, [t - fs, t, t + fs]])
            moves.append(d["actions"][e, t - fs:t + fs].reshape(2, 2 * fs))
        yield (np.stack(frames).astype(np.float32) / 255.0, np.stack(moves).astype(np.float32) / MOVE_SCALE)


def explore_turning(world, n_episodes, length=50, p_poke=0.5, seed=0):
    """explore() variant (2026-11-23, test C): pokes aimed to TURN the T. Contact points are drawn
    with probability proportional to (distance from the T's centre of mass)^2 along the outline
    (far ends of the bar and the stem), and the push goes along the inward normal, which at a far
    point usually does not pass through the centre of mass, so it applies torque."""
    import jepa.data.push_t as m
    old = m.outline_point
    cog = np.array([0.0, (30 * 120 * 15 + 30 * 90 * 75) / (30 * 120 + 30 * 90)])   # local centre of mass (bar + stem areas)

    def far_point(rng, tee_pose):
        for _ in range(50):
            k = rng.choice(len(EDGES), p=EDGE_LEN / EDGE_LEN.sum())
            a, b, n = EDGES[k]
            p = a + rng.uniform() * (b - a)
            w = np.sum((p - cog) ** 2) / 80.0 ** 2                # 80 u: about the farthest outline point
            if rng.random() < min(w, 1.0):
                break
        c, s = np.cos(tee_pose[2]), np.sin(tee_pose[2])
        R = np.array([[c, -s], [s, c]])
        return tee_pose[:2] + R @ p, R @ n, k
    m.outline_point = far_point
    try:
        return explore(world, n_episodes, length=length, p_poke=p_poke, seed=seed)
    finally:
        m.outline_point = old

