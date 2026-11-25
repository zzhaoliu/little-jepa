"""World 3: Push-T (docs/worlds/PUSH-T.md). The benchmark's physics, our world interface.

Physics = gym-pusht 0.1.8 exactly (pymunk; constants and body construction copied, including
its inertia quirk): 512 x 512 px table, no gravity, space damping 0 (the T stops the instant it
is not pushed), frictionless contact, a kinematic circular pusher (radius 15) driven by a PD
controller toward a target position, 10 physics ticks of 0.01 s per action (10 Hz).
Checked against gym-pusht step by step in tests/test_push_t.py.

State (N, 7), world units (u; the table is 512 u; one pixel of the 64x64 view = 8 u) and radians: [pusher x, y, pusher vx, vy, T x, T y, T angle].
  (T x, y) is the T body's position as in gym-pusht (not its centre of mass).
Action (N, 2): relative=True (default, as DINO-WM): a MOVE in world units, each part in
  [-REL, REL]; the pusher's target = its current position + the move, clipped to the table.
  The agent sees only pixels, so it can't name absolute coordinates. relative=False: the benchmark's absolute
  target position in [0, 512].
Frames: colour="rgb" (default, decided 2026-11-22): (N, 3, res, res), the benchmark's colours
  (white table, RoyalBlue pusher, LightSlateGray T), float32 in [0, 1]. A camera-like image: the
  agent must tell the objects apart itself. colour="masks": (N, 2, res, res), channel 0 the
  pusher, channel 1 the T (a perfect segmentation: a privilege, kept for diagnosis).
  Each pixel mixes colours by the covered fraction (4x4 sub-points per pixel), so sub-pixel
  motion shows. Row 0 = y near 0.

Two ways to run physics:
  - episodes (reset / respond / true_state): one persistent pymunk space per dot, exactly as
    gym-pusht runs (contact solver caches carry over between ticks);
  - act(state, action): from arbitrary states (imagination swaps, data), a fresh space per row
    per call. Same physics, but solver caches start empty, so long contact sequences can differ
    from a persistent run by small amounts.
"""
import numpy as np
import pymunk
from pymunk import Vec2d

SIZE, DT, TICKS, KP, KV = 512.0, 0.01, 10, 100.0, 20.0
REL = 100.0                                                 # largest relative move per action (DINO-WM's action scale)
RADIUS, SCALE, LENGTH = 15.0, 30.0, 4
WHITE, BLUE, GREY = np.array([255, 255, 255]) / 255, np.array([65, 105, 225]) / 255, np.array([119, 136, 153]) / 255
GOAL_POSE = np.array([256.0, 256.0, np.pi / 4])            # the benchmark's fixed goal (coverage protocol)
BAR = [(-LENGTH * SCALE / 2, SCALE), (LENGTH * SCALE / 2, SCALE), (LENGTH * SCALE / 2, 0), (-LENGTH * SCALE / 2, 0)]
STEM = [(-SCALE / 2, SCALE), (-SCALE / 2, LENGTH * SCALE), (SCALE / 2, LENGTH * SCALE), (SCALE / 2, SCALE)]


def _space():
    """A gym-pusht space: walls, pusher, T. -> (space, pusher body, T body)."""
    space = pymunk.Space()
    space.gravity = 0, 0
    space.damping = 0.0
    for a, b in [((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506))]:
        space.add(pymunk.Segment(space.static_body, a, b, 2))
    pusher = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
    pusher.position = (256, 400)
    space.add(pusher, pymunk.Circle(pusher, RADIUS))
    inertia = 2 * pymunk.moment_for_poly(1, vertices=BAR)  # gym-pusht's quirk: the bar's inertia twice
    tee = pymunk.Body(1, inertia)
    s1, s2 = pymunk.Poly(tee, BAR), pymunk.Poly(tee, STEM)
    tee.center_of_gravity = (s1.center_of_gravity + s2.center_of_gravity) / 2
    tee.angle, tee.position = 0, (256, 300)
    space.add(tee, s1, s2)
    return space, pusher, tee


def _set(pusher, tee, s, legacy=False):
    """pymunk rotates a body about its centre of mass, so setting the angle AFTER the position
    moves the T's position. legacy=True: gym-pusht's order (position, then angle), used by reset
    for parity with the benchmark (its documented "lands slightly off"). legacy=False: angle
    first, so the T lands exactly on the given state (act, swaps)."""
    pusher.position = (float(s[0]), float(s[1]))
    pusher.velocity = (float(s[2]), float(s[3]))
    if legacy:
        tee.position = (float(s[4]), float(s[5])); tee.angle = float(s[6])
    else:
        tee.angle = float(s[6]); tee.position = (float(s[4]), float(s[5]))
    tee.velocity, tee.angular_velocity = (0, 0), 0


def _get(pusher, tee):
    return np.array([*pusher.position, *pusher.velocity, *tee.position, tee.angle], np.float64)


def _ticks(space, pusher, target, n):
    target = Vec2d(float(target[0]), float(target[1]))
    for _ in range(n):
        acc = KP * (target - pusher.position) + KV * (Vec2d(0, 0) - pusher.velocity)
        pusher.velocity += acc * DT
        space.step(DT)


def tee_polygons(state):
    """state (N, 7) -> two (N, 4, 2) arrays: the bar's and the stem's corners in world pixels."""
    s = np.asarray(state, np.float64)
    c, si = np.cos(s[:, 6]), np.sin(s[:, 6])
    out = []
    for verts in (BAR, STEM):
        v = np.array(verts)                                   # local, relative to the body position
        x = s[:, None, 4] + c[:, None] * v[None, :, 0] - si[:, None] * v[None, :, 1]
        y = s[:, None, 5] + si[:, None] * v[None, :, 0] + c[:, None] * v[None, :, 1]
        out.append(np.stack([x, y], -1))
    return out


class PushTWorld:
    """Push-T with the agent-facing interface of the earlier worlds (reset / respond / render)."""
    ticks_per_act = TICKS

    def __init__(self, seed=0, res=64, supersample=4, relative=True, colour="rgb"):
        self.rng = np.random.default_rng(seed)
        self.res, self.ss, self.relative, self.colour = res, supersample, relative, colour
        self.channels = 3 if colour == "rgb" else 2
        lim = (-REL, REL) if relative else (0.0, SIZE)
        self.action_low = np.full(2, lim[0], np.float32)
        self.action_high = np.full(2, lim[1], np.float32)
        g = (np.arange(res * supersample) + 0.5) / (res * supersample) * SIZE   # sub-pixel centres
        self._gx, self._gy = np.meshgrid(g, g)                                   # row = y
        self._bodies = []
        self._last_frame = None

    # ---------- states and actions ----------
    def sample_states(self, n):
        """gym-pusht's reset distribution: pusher at integers in [50, 450), T at [100, 400),
        angle uniform in (-pi, pi), everything still."""
        s = np.zeros((n, 7))
        s[:, 0:2] = self.rng.integers(50, 450, (n, 2))
        s[:, 4:6] = self.rng.integers(100, 400, (n, 2))
        s[:, 6] = self.rng.uniform(-np.pi, np.pi, n)
        return s

    def sample_actions(self, n):
        return self.rng.uniform(self.action_low, self.action_high, (n, 2))

    def target(self, pusher_xy, action):
        """Action -> absolute target. Relative moves are clipped to their box first; absolute
        targets are NOT clipped (gym-pusht doesn't clip them either)."""
        a = np.asarray(action, np.float64)
        if not self.relative:
            return a
        # the pusher is kinematic: walls don't stop it. Keep its target on the table, as the
        # benchmark's absolute targets in [0, 512] do (found 2026-11-22: without this the pusher
        # left the table in 3.6% of exploration states).
        tg = np.asarray(pusher_xy, np.float64) + np.clip(a, self.action_low, self.action_high)
        return np.clip(tg, 0.0, SIZE)

    def act(self, state, action, ticks=TICKS):
        """From arbitrary states: hold each target for `ticks` ticks. A fresh space per row."""
        out = np.empty((len(state), 7))
        state = np.asarray(state, np.float64)
        tg = self.target(state[:, :2], action)
        for i, (s, a) in enumerate(zip(state, tg)):
            space, pusher, tee = _space()
            _set(pusher, tee, s)
            _ticks(space, pusher, a, ticks)
            out[i] = _get(pusher, tee)
        return out

    # ---------- the body face (episodes; persistent spaces, as gym-pusht) ----------
    def reset(self, n=1, start=None):
        """Start n episodes. start: optional (n, 5) or (n, 7) states. As gym-pusht's reset: set
        the state, then one physics tick of 0.01 s. -> frames (n, 2 [before, now], C, res, res)."""
        start = self.sample_states(n) if start is None else np.asarray(start, np.float64)
        if start.shape[1] == 5:
            start = np.hstack([start[:, :2], np.zeros((len(start), 2)), start[:, 2:]])
        self._bodies = []
        for s in start:
            space, pusher, tee = _space()
            _set(pusher, tee, s, legacy=True)
            space.step(DT)
            self._bodies.append((space, pusher, tee))
        f = self.render(self.true_state())
        self._last_frame = f
        return np.stack([f, f], 1)

    def respond(self, action):
        """One action per episode (target positions (n, 2)). -> frames (n, 2 [previous, now], C, res, res)."""
        tg = self.target(self.true_state()[:, :2], action)
        for (space, pusher, tee), a in zip(self._bodies, tg):
            _ticks(space, pusher, a, TICKS)
        f = self.render(self.true_state())
        out = np.stack([self._last_frame, f], 1)
        self._last_frame = f
        return out

    def true_state(self):
        return np.stack([_get(p, t) for _, p, t in self._bodies])

    # ---------- rendering ----------
    def render(self, state, batch=64):
        """state (N, 7) -> frames (N, C, res, res) float32 (C = 3 rgb, 2 masks)."""
        state = np.asarray(state, np.float64)
        out = np.empty((len(state), self.channels, self.res, self.res), np.float32)
        r, ss = self.res, self.ss
        for b in range(0, len(state), batch):
            s = state[b:b + batch]
            gx, gy = self._gx[None], self._gy[None]
            pusher = ((gx - s[:, 0, None, None]) ** 2 + (gy - s[:, 1, None, None]) ** 2) <= RADIUS ** 2
            # the T: a point is inside if, in the T's own frame, it lies in the bar or the stem
            dx, dy = gx - s[:, 4, None, None], gy - s[:, 5, None, None]
            c, si = np.cos(s[:, 6])[:, None, None], np.sin(s[:, 6])[:, None, None]
            lx, ly = c * dx + si * dy, -si * dx + c * dy
            bar = (np.abs(lx) <= LENGTH * SCALE / 2) & (ly >= 0) & (ly <= SCALE)
            stem = (np.abs(lx) <= SCALE / 2) & (ly >= SCALE) & (ly <= LENGTH * SCALE)
            fp = pusher.reshape(len(s), r, ss, r, ss).mean((2, 4))
            ft = (bar | stem).reshape(len(s), r, ss, r, ss).mean((2, 4))
            if self.colour == "rgb":                           # the two never overlap (contact only)
                for ch in range(3):
                    out[b:b + batch, ch] = WHITE[ch] * (1 - fp - ft) + BLUE[ch] * fp + GREY[ch] * ft
            else:
                out[b:b + batch, 0], out[b:b + batch, 1] = fp, ft
        return out


# ---------- scoring ----------
def dino_wm_success(state, goal):
    """DINO-WM's Push-T test (pusht_wrapper.eval_state): |(pusher xy, T xy) - goal's| < 20 px
    AND T angle within pi/9 (20 degrees). state, goal (N, 7) -> bool (N,)."""
    s, g = np.asarray(state), np.asarray(goal)
    pos = np.linalg.norm(np.hstack([s[:, 0:2] - g[:, 0:2], s[:, 4:6] - g[:, 4:6]]), axis=1)
    da = np.abs(s[:, 6] - g[:, 6]) % (2 * np.pi)
    da = np.minimum(da, 2 * np.pi - da)
    return (pos < 20) & (da < np.pi / 9)


def coverage(state, goal_pose=GOAL_POSE):
    """The Diffusion Policy protocol: area(T at goal pose AND T now) / area(T). Needs shapely."""
    import shapely.geometry as sg
    gp = np.zeros((1, 7)); gp[0, 4:7] = goal_pose
    goal = sg.MultiPolygon([sg.Polygon(p[0]) for p in tee_polygons(gp)])
    out = []
    for s in np.asarray(state):
        now = sg.MultiPolygon([sg.Polygon(p[0]) for p in tee_polygons(s[None])])
        out.append(goal.intersection(now).area / goal.area)
    return np.array(out)
