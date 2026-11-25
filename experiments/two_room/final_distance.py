"""Look (no rule), after E44: how far outside the success line do the 48k agent's failures end?
Replays the 48k agent (E43 cache, = E42 S48; BASE settings: learned imagination, CEM 300, seed 0)
on all 200 Two-Room tasks and stores the final true state (distance AND speed, not only the class).
Run one seed: PYTHONPATH=. python experiments/two_room/final_distance.py SEED  (out/final_distance_seedSEED.npz)"""
import sys, numpy as np, torch
torch.set_num_threads(1)
from experiments.two_room.two_room_r0 import tr_start, tr_goal
from experiments.two_room.swap_failures_48k import build
from experiments.two_room.swap_near_miss import play, classify

seed = int(sys.argv[1])
agent, critic = build(seed)
final = play(agent, critic, tr_start, tr_goal, False, 300, 30, 0)
o = classify(final, tr_goal)
np.savez(f"out/final_distance_seed{seed}.npz", final=final, outcome=o.astype(str))
print(f"seed {seed}: success {(o == 'SUCCESS').mean():.1%}", flush=True)
