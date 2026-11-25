"""World 2: Two-Room (docs/worlds/TWO-ROOM.md, MILESTONE-2). The point mass plus an inner wall
with a door: one change from world 1, so it subclasses it."""
import numpy as np
from jepa.worlds.point_mass import PointMassWorld


class TwoRoomWorld(PointMassWorld):
    """The point mass with ONE change: an inner wall at x = 0.5 with a door (docs/worlds/TWO-ROOM.md).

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
        """First contact along this tick's straight path old -> new (docs/worlds/TWO-ROOM.md, section 3).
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
