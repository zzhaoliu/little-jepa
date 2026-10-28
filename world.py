"""Worlds. Everything special about a world (dynamics, ranges, look) lives in its class.

Contract: CONTRACTS.md, section "World". All arrays are numpy float32, batch-first.
"""
import numpy as np
  

class PointMassWorld:
    """A dot on a 1x1 table with friction. State = [x, y, vx, vy], action = [ax, ay].

    Two faces:
      sim face  (step, render, sample_states, sample_actions): any state, for data + scoring
      body face (reset, respond): only actions in, only frames out, like a real arm
    """

    def __init__(self, res=32, blob_px=1, ticks_per_act=5, friction=0.8, dt=0.1):
        """Settings are fixed for the world's whole life (convention 5)."""
        self.res = res
        self.blob_px = blob_px
        self.ticks_per_act = ticks_per_act
        self.friction = friction
        self.dt = dt
        self.action_low = np.array([-1, -1], dtype=np.float32)   # (2,) the box
        self.action_high = np.array([1, 1], dtype=np.float32)    # (2,)
        self._state = None   # hidden state of the body face, (N, 4)

    # ---------- sim face ----------
    def step(self, state, action):
        """ONE tick. state (N, 4), action (N, 2) -> next_state (N, 4)."""
        raise NotImplementedError

    def render(self, state):
        """state (N, 4) -> frames (N, res, res), values 0..1, Gaussian blob."""
        raise NotImplementedError

    def sample_states(self, n):
        """n -> state (n, 4), only valid states (position on the table)."""
        raise NotImplementedError

    def sample_actions(self, n):
        """n -> action (n, 2), inside [action_low, action_high]."""
        raise NotImplementedError

    # ---------- body face ----------
    def reset(self, n=1):
        """Start n dots, standing still (v = 0). -> frames (n, 2, res, res), same frame twice."""
        raise NotImplementedError

    def respond(self, action):
        """Hold action (N, 2) for ticks_per_act ticks. -> frames (N, 2, res, res) [before, after]."""
        raise NotImplementedError

    def true_state(self):
        """Sim only, answer key for scoring. The agent never calls this. -> state (N, 4)."""
        raise NotImplementedError
