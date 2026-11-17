"""Worlds. Everything special about a world (dynamics, ranges, look) lives in its class.

Contract: docs/CONTRACTS.md, section "World". All arrays are numpy float32, batch-first.
"""
import numpy as np
  

class PointMassWorld:
    """A dot on a 1x1 table with friction. State = [x, y, vx, vy], action = [ax, ay].

    Two faces:
      sim face  (step, render, sample_states, sample_actions): any state, for data + scoring
      body face (reset, respond): only actions in, only frames out, like a real arm
    """

    def __init__(self, res=32, blob_px=1, ticks_per_act=5, friction=0.8, dt=0.1, seed=0):
        """Settings are fixed for the world's whole life (convention 5)."""
        self.rng = np.random.default_rng(seed)   # the world's own dice: same seed, same data
        self.res = res
        self.blob_px = blob_px
        self.ticks_per_act = ticks_per_act
        self.friction = friction
        self.dt = dt
        self.action_low = np.array([-1, -1], dtype=np.float32)   # (2,) the box
        self.action_high = np.array([1, 1], dtype=np.float32)    # (2,)
        self._state = None        # hidden state of the body face, (N, 4)
        self._last_frame = None   # last frame respond/reset returned, (N, res, res)

    # ---------- sim face ----------
    def step(self, state, action):
        """ONE tick. state (N, 4), action (N, 2) -> next_state (N, 4)."""
        a = np.clip(action, self.action_low, self.action_high)   # motors have limits
        p, v = state[:, :2], state[:, 2:]                        # position, velocity (N, 2)
        v = v * self.friction + a * self.dt                      # friction slows, push speeds up
        p = p + v * self.dt                                      # move
        hit_wall = (p < 0) | (p > 1)                             # per axis (N, 2)
        p, v = np.clip(p, 0, 1), np.where(hit_wall, 0, v)        # stop at the wall, that axis only
        return np.hstack((p, v)).astype(np.float32)

    def render(self, state):
        """state (N, 4) -> frames (N, res, res), values 0..1, Gaussian blob."""
        y, x = np.mgrid[0:self.res, 0:self.res] / (self.res - 1)   # pixel centres, (res, res)
        d2 = ((x[None] - state[:, 0, None, None]) ** 2 +             # squared distance from each
              (y[None] - state[:, 1, None, None]) ** 2)              # pixel to the dot, (N, res, res)
        sd = self.blob_px / (self.res - 1)                           # blob_px pixels away -> ~61% bright
        return np.exp(-d2 / (2 * sd ** 2)).astype(np.float32)

    def sample_states(self, n):
        """n -> state (n, 4), only valid states (position on the table)."""
        p = self.rng.uniform(0, 1, (n, 2))          # anywhere on the table, corners included
        v = self.rng.uniform(-0.5, 0.5, (n, 2))     # any speed, either direction
        return np.hstack((p, v)).astype(np.float32)

    def sample_actions(self, n):
        """n -> action (n, 2), inside [action_low, action_high]."""
        return self.rng.uniform(self.action_low, self.action_high, (n, 2)).astype(np.float32)

    # ---------- body face ----------
    def reset(self, n=1, start=None):
        """Start n dots, standing still (v = 0). -> frames (n, 2, res, res), same frame twice.
        start: optional (n, 4) states to start from (for a fixed evaluation task set)."""
        state = self.sample_states(n) if start is None else np.array(start, dtype=np.float32)
        state[:, 2:] = 0                           # still, so the duplicated frame tells the truth
        self._state = state
        self._last_frame = self.render(state)
        return np.stack([self._last_frame, self._last_frame], axis=1)

    def respond(self, action):
        """Hold action (N, 2) for ticks_per_act ticks. -> frames (N, 2, res, res) [before, after]."""
        before = self._last_frame                  # remembered, like a camera (no re-shooting the past)
        for _ in range(self.ticks_per_act):
            self._state = self.step(self._state, action)
        self._last_frame = self.render(self._state)
        return np.stack([before, self._last_frame], axis=1)

    def true_state(self):
        """Sim only, answer key for scoring. The agent never calls this. -> state (N, 4)."""
        return self._state.copy()                  # a copy, so nobody can secretly move the dot


class TwoRoomWorld(PointMassWorld):
    """The point mass with ONE change: an inner wall at x = 0.5 with a door (docs/WORLD-TWO-ROOM.md).

    Same state, action, friction, pushes, outer walls, camera. New:
      - solid wall: x in [WALL_X - HALF, WALL_X + HALF] and y outside [DOOR_LO, DOOR_HI]
      - the wall is drawn in every frame (shade WALL_SHADE); the dot is drawn on top
      - sample_states never puts the dot inside the solid wall
    """
    WALL_X, HALF = 0.5, 1 / 31            # 2 pixel columns at 32x32 (centres 15/31 and 16/31)
    DOOR_LO, DOOR_HI = 0.4, 0.6           # 6 pixel rows open
    WALL_SHADE = 0.5
    EPS = 1e-5                            # float32 tolerance: within EPS of a face counts as touching

    def in_solid(self, p):
        """p (N, 2) -> bool (N,): inside the solid wall (touching a face is NOT inside).
        EPS: float32(0.5 - 1/31) lands 1e-9 INSIDE the band, so without it a dot put exactly on a
        face would count as inside."""
        in_band = np.abs(p[:, 0] - self.WALL_X) < self.HALF - self.EPS
        in_door = (p[:, 1] >= self.DOOR_LO - self.EPS) & (p[:, 1] <= self.DOOR_HI + self.EPS)   # touching an edge = in the doorway
        return in_band & ~in_door

    def step(self, state, action):
        """ONE tick: the point-mass tick (friction, push, outer walls), then the inner wall."""
        new = super().step(state, action)
        return self.inner_wall(state, new)

    def inner_wall(self, old, new):
        """First contact along this tick's straight path old -> new (docs/WORLD-TWO-ROOM.md, section 3).
        old, new: states (N, 4) before and after one tick (outer walls already applied).
        -> corrected new state (N, 4), float32. Tests: tests/test_two_room.py.

        The solid wall = two boxes (lower block, upper block). Path: P(t) = old + t * d, t in [0, 1].
        Per box and axis, the path is inside that axis's range for t in [t_in, t_out]; it is inside
        the BOX once inside both ranges, i.e. from the LATER t_in. That later axis is the surface
        touched first (axis 0 = a face, axis 1 = a door edge). Earliest box wins. On contact: that
        axis's coordinate goes onto the surface, its speed to 0; the other axis keeps its new
        coordinate and speed (slides). Exact corner (equal t_in): argmax picks axis 0, the face."""
        n = len(old)
        out = new.astype(np.float64)                       # float64 for the geometry, back to float32 at the end
        o = old[:, :2].astype(np.float64)                  # (N, 2) start of the path
        d = out[:, :2] - o                                 # (N, 2) the move this tick
        x_lo, x_hi = self.WALL_X - self.HALF, self.WALL_X + self.HALF
        boxes = [(np.array([x_lo, -1.0]), np.array([x_hi, self.DOOR_LO])),   # lower block (y below the table is harmless)
                 (np.array([x_lo, self.DOOR_HI]), np.array([x_hi, 2.0]))]    # upper block
        best_t = np.full(n, np.inf)                        # earliest contact so far (inf = none)
        axis = np.zeros(n, int)                            # which coordinate hits (0 = x face, 1 = y door edge)
        surface = np.zeros(n)                              # where that coordinate stops
        rows = np.arange(n)
        for lo, hi in boxes:
            lo_in, hi_in = lo + self.EPS, hi - self.EPS    # shrink by EPS: touching a surface is not entering
            with np.errstate(divide="ignore", invalid="ignore"):
                ta, tb = (lo_in - o) / d, (hi_in - o) / d  # when the path crosses each bound, per axis (N, 2)
            t_in, t_out = np.minimum(ta, tb), np.maximum(ta, tb)
            still = d == 0                                 # no motion on that axis: inside the range always or never
            inside = (o > lo_in) & (o < hi_in)
            t_in = np.where(still, np.where(inside, -np.inf, np.inf), t_in)
            t_out = np.where(still, np.where(inside, np.inf, -np.inf), t_out)
            ax = np.argmax(t_in, 1)                        # the axis entered LATER = surface touched first
            enter, leave = t_in.max(1), t_out.min(1)       # inside the box for t in (enter, leave)
            hit = (enter < leave) & (enter >= 0) & (enter < 1) & (enter < best_t)
            stop = np.where(d[rows, ax] > 0, lo[ax], hi[ax])   # moving +: stop on the low side, else the high side
            best_t[hit], axis[hit], surface[hit] = enter[hit], ax[hit], stop[hit]
        r = np.where(np.isfinite(best_t))[0]               # dots that touched the wall this tick
        out[r, axis[r]] = surface[r]                       # onto the surface
        out[r, 2 + axis[r]] = 0                            # lose the speed into it; the other axis slides
        return out.astype(np.float32)

    def render(self, state):
        """state (N, 4) -> frames (N, res, res): the wall (constant) and the dot on top."""
        frames = super().render(state)
        return np.maximum(frames, self.wall_image()[None])

    def wall_image(self):
        """(res, res): WALL_SHADE on solid-wall pixels, 0 elsewhere."""
        y, x = np.mgrid[0:self.res, 0:self.res] / (self.res - 1)
        solid = self.in_solid(np.stack([x.ravel(), y.ravel()], 1)).reshape(self.res, self.res)
        return (solid * self.WALL_SHADE).astype(np.float32)

    def sample_states(self, n):
        """n -> state (n, 4): anywhere outside the solid wall, any speed (redraw the bad ones)."""
        s = super().sample_states(n)
        bad = self.in_solid(s[:, :2])
        while bad.any():
            s[bad] = super().sample_states(int(bad.sum()))
            bad = self.in_solid(s[:, :2])
        return s
