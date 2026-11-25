# World sheet: Two-Room

The point-mass world with ONE change: an inner wall with a door. Code: `TwoRoomWorld` in
`jepa/worlds/point_mass.py`; tests: `tests/test_two_room.py`.

## Why this world
- Flat point mass is nearly solved (99.5%). Its random walks cover every place and every
  stop, so they hide the critic-data problem (BOARD, open question 7).
- Here random walks rarely pass the door, so the critic's data falls short by nature, not
  because we starved it.
- LeWM and PLDM test on a Two-Room world too, so there are published numbers to compare with
  (with care, see "Differences from LeWM's Two-Room").

## 1. State and action: unchanged
- State: x, y (position on the 1x1 table), vx, vy (velocity).
- Action: a push (ax, ay), each between -1 and +1, held for 5 ticks.

## 2. Dynamics of one tick
1. Friction and the push: `v = 0.8 v + 0.1 a`.
2. Move: `p = p + 0.1 v`.
3. Outer walls: clip the position to [0, 1]; on an axis that hit, set that speed to 0.
4. **New: the inner wall** (the collision rule below).

Steps 1-3 are the point-mass tick, unchanged (`super().step`). Step 4 runs after them on every
tick, comparing the state before the tick (old) with the state after (new).

## 3. The inner wall
- Position: the band x in [0.5 - 1/31, 0.5 + 1/31] = [0.468, 0.532]. At 32x32 that is exactly 2
  pixel columns (pixel centres 15/31 = 0.484 and 16/31 = 0.516).
- Door: y in [0.4, 0.6], so 6 pixel rows are open. The rest of the band is solid.
- Solid = inside the band (strictly) AND outside the door. Touching a face or a door edge is
  allowed. `in_solid(p)` answers this; it is already written.
- Float tolerance: `EPS = 1e-5`. float32(0.5 - 1/31) lands 1e-9 INSIDE the band, so a dot put
  exactly on a face would count as inside without it.

### Why checking only where the dot lands is NOT enough (found by the learner, 2026-11-18)
1. Within ONE tick the dot moves in a straight line: `p += 0.1 v`, with v fixed for that tick.
   Across the 5 ticks of one push the path bends, but only between ticks. Since the rule runs on
   every tick, a velocity that turns during a push is handled.
2. The outer walls are each a half-plane: if both ends of a straight segment are on the table
   side, the whole segment is. So "clip where it lands" was exact for them.
3. The space around the inner wall has corners (it is not convex). Both ends can be free while
   the segment between them passes through solid wall. And when the end IS in solid wall, its
   start alone does not say which surface was touched first.
4. Three cases the landing-only rule got wrong (now tests):
   - from the side at door height, moving diagonally: it enters the doorway first, then touches
     the door EDGE (not the face);
   - corner cut: it starts below the door, lands in the doorway (free), but crosses the face at
     y < 0.4 on the way;
   - measured: 0.21% of random ticks cut a corner (10,431 of 5M), about as many as the
     ticks that change side (15,758). That is not rare compared with door passages.
5. Still true: a dot can't jump the whole band in one tick (at most 0.05 per axis, band 0.065).

### The collision rule (`TwoRoomWorld.inner_wall(old, new)`): first contact
The solid wall is two boxes: the lower block (band x, y < 0.4) and the upper block (band x,
y > 0.6). For every dot, follow the straight segment old -> new (t from 0 to 1):
1. For each box, find when the segment enters it (if ever), from 0 to 1. A segment is inside a
   box when it is inside BOTH the box's x-range and its y-range, so it enters when the LATER of the
   two ranges is entered. That later axis is the surface it touched first: x means a face, y means
   a door edge. (The "slab method" for ray-box tests.)
2. Take the earliest entry of the two boxes. No entry in [0, 1) means no contact: leave the dot.
3. On contact: put that axis's coordinate on the surface touched, and set that axis's speed to 0.
   Leave the other axis's coordinate (the NEW one) and speed, so the dot slides for the rest of the
   tick. Sliding along a face or a door edge can't enter solid wall.
4. Exactly at a corner (both entries at the same time): either choice; say which one in the code.
5. Use `EPS` as in `in_solid`. Return float32.

This is the same rule as the outer walls: stop at the surface, lose the speed into it, keep the
speed along it. Only now we find the surface by the path, not by the landing point.

`tests/test_two_room.py` checks ten cases about the wall:
- blocked from the left;
- blocked from the right;
- sliding along the wall;
- passing through the door;
- door edges blocking inside the doorway;
- diagonal from the side hitting the door edge;
- no corner cut;
- never landing inside the solid wall (5000 random dots, 50 ticks);
- the path never crossing the solid wall (21 points per tick);
- outer walls unchanged.
`inner_wall` (written by Claude at the learner's request, 2026-11-18) passes all 12. The
landing-only rule fails the 3 new ones.

## 4. Constraints and where each is enforced
| Constraint | Where |
|---|---|
| push inside [-1, 1]^2 | `PointMassWorld.step`: `np.clip(action, ...)` |
| dot on the table | `PointMassWorld.step`: clip to [0, 1], speed on that axis 0 |
| dot not inside the inner wall, path never through it | `TwoRoomWorld.inner_wall` |
| start states and data never inside the wall | `TwoRoomWorld.sample_states` redraws bad ones |

## 5. What the camera shows
- 32x32. The wall is drawn at shade 0.5 in every frame; the dot (a soft blob, brightness up to
  1) is drawn on top: `max(wall, dot)`.
- The wall never moves. It carries no information within a world, but the encoder sees it,
  as it will see layouts later.
- As before, one frame hides the velocity: two frames + the last push.

## 6. Hand numbers
- One full push from rest: moves ~0.12, speed ~0.34 after it (unchanged).
- Room centre (0.25, 0.5) to the other room's centre (0.75, 0.5), straight through the door:
  3 full pushes to pass x = 0.75 (plus braking to stop).
- Corner to opposite corner, e.g. (0.1, 0.1) -> (0.9, 0.1): no straight line. The dot must
  climb to the door (y 0.4-0.6), pass, and come down again: about 1.0 of path (via (0.5, 0.4))
  instead of 0.8.
  The first pushes must go AWAY from the goal in y: the first case where greedy is wrong.

## 7. Coverage (what random data contains; measured, seed 0)
| | open table | two rooms |
|---|---|---|
| random walks that ever change side | 66.8% | 23.1% |
| critic examples whose start and goal are on opposite sides | 17.9% | **5.3%** |
| world-model records (3 frames) that change side | 14.6% | 3.1% |

Prediction from this table: the world model sees few door passages (3%), and the critic sees
about 3x fewer cross-room examples than before. Cross-room tasks are where to look first.

## 8. Tasks and success (proposal for E30, to be decided)
- 200 fixed tasks; start and goal both still and outside the wall.
- Split the results by **same room** and **other room** (and the old wall/centre split).
- Success unchanged: within 0.05 AND speed < 0.05 at the end of 40 pushes.

## Differences from LeWM's Two-Room (`stable_worldmodel` TwoRoom-v1)
- **No inertia there:** the action is a velocity (position += action x speed). Ours keeps
  friction and momentum. So one frame suffices there (history 1); our encoder still needs
  two frames.
- **Their data comes from an expert-like policy** that heads to the door. Ours: random walks.
- 224x224 colour, the agent is a disk (radius 7 px), door size varies. Their success: within
  16 px of the target (no stillness).
- So their numbers are a reference, not a like-for-like comparison.
