"""World 1: the point mass (MILESTONE-1). A dot on a 1x1 table with friction.

Everything special about a world (dynamics, ranges, look) lives in its class. All arrays are
numpy float32, batch-first (docs/archive/CONTRACTS.md, conventions).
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
