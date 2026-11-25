# World 1: the point mass (closed 2026-11-17)

Code: `jepa/worlds/point_mass.py` (`PointMassWorld`); tests: `tests/test_point_mass.py`.
The full story: docs/milestones/MILESTONE-1.md (Part 1.1 has this sheet in slow form).

1. **State:** position (x, y) on a 1x1 table and velocity (vx, vy).
2. **Action:** a push (ax, ay), each part in [-1, 1], held for 5 ticks.
3. **One tick:** `v = 0.8 v + 0.1 a`, then `p = p + 0.1 v` (friction keeps 80% of the speed).
4. **Constraint:** the outer walls. A step that would leave the table is clipped to the edge and
   that axis's speed set to 0 (`PointMassWorld.step`).
5. **Camera:** 32x32 pictures, a soft blob at the dot (one frame hides velocity, so the
   two-frame stack's observation is 2 frames + the push between them).
6. **Hand numbers:** one push from rest moves about 0.12 and leaves the dot at speed about 0.34;
   about 5 pushes cross 0.7.
7. **Task:** start still, end within 0.05 of the goal AND speed below 0.05; 40 pushes;
   200 fixed tasks (`jepa/evaluation/reaching.py`, seed 123).

World 2 (Two-Room) is this world plus an inner wall with a door: docs/worlds/TWO-ROOM.md.
