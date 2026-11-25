"""Two-Room: the inner wall rule (docs/worlds/TWO-ROOM.md). Fails until inner_wall is written."""
import numpy as np
from jepa.worlds.two_room import TwoRoomWorld

W = TwoRoomWorld(seed=0)
LEFT_FACE, RIGHT_FACE = W.WALL_X - W.HALF, W.WALL_X + W.HALF


def run(state, push, ticks):
    s = np.array([state], np.float32)
    for _ in range(ticks):
        s = W.step(s, np.array([push], np.float32))
    return s[0]


def test_blocked_from_the_left():
    s = run([0.40, 0.20, 0.0, 0.0], [1, 0], 30)          # push right below the door
    assert abs(s[0] - LEFT_FACE) < 1e-6 and s[2] == 0     # stuck at the left face, x-speed 0
    assert abs(s[1] - 0.20) < 1e-6                        # y untouched


def test_blocked_from_the_right():
    s = run([0.60, 0.80, 0.0, 0.0], [-1, 0], 30)
    assert abs(s[0] - RIGHT_FACE) < 1e-6 and s[2] == 0


def test_slides_along_the_wall():
    s = run([0.45, 0.10, 0.0, 0.0], [1, 0.3], 5)          # pressing right while drifting up
    assert abs(s[0] - LEFT_FACE) < 1e-6 and s[1] > 0.10 and s[3] > 0


def test_passes_through_the_door():
    s = run([0.30, 0.50, 0.0, 0.0], [1, 0], 30)
    assert s[0] > RIGHT_FACE


def test_door_edges_block_inside_the_doorway():
    s = run([0.50, 0.50, 0.0, 0.0], [0, 1], 30)          # in the doorway, pushing up
    assert abs(s[1] - W.DOOR_HI) < 1e-6 and s[3] == 0 and abs(s[0] - 0.50) < 1e-6


def test_never_inside_the_solid_wall():
    s = W.sample_states(5000)
    a = W.sample_actions(5000)
    for _ in range(50):
        s = W.step(s, a)
        assert not W.in_solid(s[:, :2]).any()


def test_outer_walls_unchanged():
    s = run([0.20, 0.90, 0.0, 0.0], [0, 1], 30)
    assert abs(s[1] - 1.0) < 1e-6 and s[3] == 0


def test_render_shows_wall_and_dot():
    f = W.render(np.array([[0.25, 0.25, 0, 0]], np.float32))[0]
    assert f[0, 15] == W.WALL_SHADE and f[15, 15] < 1e-6  # wall below the door, gap in the door
    assert f.max() > W.WALL_SHADE                         # the dot is drawn on top


def test_sample_states_outside_solid():
    assert not W.in_solid(W.sample_states(10000)[:, :2]).any()


# ---- first contact along the path, not just where the dot lands (the user's three cases) ----
# Within ONE tick the dot moves in a straight line (p += 0.1 * v, v fixed for that tick).
# These call inner_wall(old, new) directly with a hand-made tick.

def test_diagonal_from_the_side_hits_the_door_edge():
    # starts left of the band at door height, moves up-right: enters the doorway at y = 0.588,
    # then reaches y = 0.6 while inside the band -> the DOOR EDGE is touched first, not the face
    old = np.array([[0.46, 0.58, 0.3, 0.3]], np.float32)
    new = np.array([[0.49, 0.61, 0.3, 0.3]], np.float32)
    s = W.inner_wall(old, new)[0]
    assert abs(s[1] - W.DOOR_HI) < 1e-6 and s[3] == 0      # stopped on the edge, y-speed 0
    assert abs(s[0] - 0.49) < 1e-6 and s[2] > 0            # x keeps going (slides along the edge)


def test_corner_is_not_cut():
    # starts below the door, lands inside the doorway (NOT solid), but the straight path crosses
    # the face at y = 0.397 < 0.4: it would cut the corner of the lower block
    old = np.array([[0.46, 0.38, 0.2, 0.4]], np.float32)
    new = np.array([[0.48, 0.42, 0.2, 0.4]], np.float32)
    s = W.inner_wall(old, new)[0]
    assert abs(s[0] - LEFT_FACE) < 1e-6 and s[2] == 0      # stopped on the face, x-speed 0
    assert abs(s[1] - 0.42) < 1e-6 and s[3] > 0            # y keeps going (slides up the face)


def test_path_never_crosses_the_solid_wall():
    # stronger than "never lands inside": 21 points along every tick's straight path
    s, a = W.sample_states(5000), W.sample_actions(5000)
    t = np.linspace(0, 1, 21)[:, None, None]
    for _ in range(50):
        n = W.step(s, a)
        assert not W.in_solid((s[None, :, :2] + t * (n - s)[None, :, :2]).reshape(-1, 2)).any()
        s = n
