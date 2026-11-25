"""Failure analysis (look, no rule): what kinds of failures, how bad, and how many.

Uses the per-task records saved by E30 (out/e30_seedS.json, key "_per_task"), so nothing reruns.
Every one of the 200 tasks x 5 seeds ends in exactly one outcome:
  SUCCESS          reached (< 0.05) AND still (speed < 0.05)
  NOT SETTLED      reached, but still moving at the end
  INNER-WALL PIN   not reached, ended touching the inner wall
  OUTER-WALL PIN   not reached, ended on the table's edge (and not on the inner wall)
  NEAR MISS        not reached, not pinned, ended 0.05-0.3 from the goal
  FAR MISS         not reached, not pinned, ended more than 0.3 from the goal
Severity = final distance to the goal (median and quartiles), in world units and in "success
radii" (0.05).
Run: PYTHONPATH=. python experiments/two_room/failure_analysis.py [AGENT ...]   (default N100; E30 keys:
Z, N10, F10, N100, F100)"""
import sys, json, numpy as np
from jepa.evaluation.reaching import NEAR_WALL
from experiments.two_room.two_room_r0 import SPLITS, BINS, tr_goal

OUTCOMES = ["SUCCESS", "NOT SETTLED", "INNER-WALL PIN", "OUTER-WALL PIN", "NEAR MISS", "FAR MISS"]


def outcomes(p):
    reached, still = np.array(p["reached"], bool), np.array(p["still"], bool)
    inner, outer, d = np.array(p["inner_pin"], bool), np.array(p["outer_pin"], bool), np.array(p["dist"])
    o = np.full(len(d), "", dtype=object)
    o[reached & still] = "SUCCESS"
    o[reached & ~still] = "NOT SETTLED"
    o[~reached & inner] = "INNER-WALL PIN"
    o[~reached & ~inner & outer] = "OUTER-WALL PIN"
    rest = ~reached & ~inner & ~outer
    o[rest & (d <= 0.3)] = "NEAR MISS"
    o[rest & (d > 0.3)] = "FAR MISS"
    return o, d


def analyse(agent):
    R = [json.load(open(f"out/e30_seed{s}.json"))[agent]["_per_task"] for s in range(5)]
    O, D = zip(*[outcomes(p) for p in R]); O, D = np.concatenate(O), np.concatenate(D)
    n = len(O); fails = O != "SUCCESS"; nf = fails.sum()
    goal_wall = (np.minimum(tr_goal[:, :2], 1 - tr_goal[:, :2]) < NEAR_WALL).any(1)
    groups = {**SPLITS, **BINS, "goal near outer wall": goal_wall, "goal in the open": ~goal_wall}
    G = {k: np.tile(m, 5) for k, m in groups.items()}
    print(f"\n=== {agent}: {n} tests (200 tasks x 5 seeds), {nf} failures ({nf / n:.1%}) ===")
    print(f"  {'outcome':16s}{'% of all':>9s}{'% of fails':>11s}{'final dist median [q25, q75]':>32s}{'in radii':>10s}")
    for k in OUTCOMES:
        m = O == k
        q = np.percentile(D[m], [25, 50, 75]) if m.any() else [np.nan] * 3
        pf = f"{m.sum() / nf:11.1%}" if k != "SUCCESS" else f"{'':11s}"
        print(f"  {k:16s}{m.mean():9.1%}{pf}{q[1]:12.3f} [{q[0]:.3f}, {q[2]:.3f}]{q[1] / 0.05:10.1f}")
    print(f"\n  where the failures are (share of each task group ending in each outcome; n = tests in the group)")
    print(f"  {'group':22s}{'n':>6s}" + "".join(f"{k[:11]:>12s}" for k in OUTCOMES))
    for g, m in G.items():
        print(f"  {g:22s}{m.sum():6d}" + "".join(f"{(O[m] == k).mean():12.1%}" for k in OUTCOMES))
    print(f"\n  share of ALL failures coming from each group (vs the group's share of tests)")
    for g, m in G.items():
        print(f"  {g:22s} {(fails & m).sum() / nf:6.1%} of failures   ({m.mean():5.1%} of tests)")


if __name__ == "__main__":
    for a in (sys.argv[1:] or ["N100"]):
        analyse(a)
