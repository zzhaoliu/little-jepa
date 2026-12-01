"""E51 check: why did the recorder not reproduce every E50 part 3 outcome? One chunk (val, seed 1, chunk 2; 3 of 70
runs differed), in a fresh process: plain evaluate (no recording) twice, and the recorder twice. Compares outcomes."""
import json
import numpy as np
from lewm_heldout_eval import CHUNK, SETS, evaluate, load, setup, tasks
from lewm_record import record
_, proc, tf, m = setup(); ds = load(SETS['val']); e, s = tasks(ds); sl = slice(2 * CHUNK, 3 * CHUNK); seed = 1002
old = np.array(json.load(open('out/e50_heldout/val_seed1_chunk2.json'))['success']); R0 = np.load('out/e51_footprints/val_seed1_chunk2.npz')
P = [evaluate(ds, e[sl], s[sl], seed, proc, tf, m) for _ in range(2)]
R = [record(ds, e[sl], s[sl], seed, proc, tf, m) for _ in range(2)]
runs = {'stored plain': old, 'stored recorder': R0['success'], 'plain 1': P[0], 'plain 2': P[1], 'rec 1': R[0]['success'], 'rec 2': R[1]['success']}
for a in runs: print('RES', a, 'differs from', {b: int((runs[a] != runs[b]).sum()) for b in runs}, flush=True)
for nm, x in (('rec1 vs rec2', (R[0], R[1])), ('rec1 vs stored rec', (R[0], R0))):
    for k in ('costs', 'mean', 'zhat', 'state', 'z'):
        a, b = x[0][k], x[1][k]; d = np.abs(a - b); r0 = d[:, 0] if d.ndim > 2 and k in ('costs', 'mean', 'zhat') else d
        print('RES', nm, k, 'max diff', np.nanmax(d), '| plan 0 runs that differ at all', int((np.nanmax(r0.reshape(len(r0), -1), 1) > 0).sum()), 'of', len(r0), flush=True)
d = np.abs(R[0]['costs'][:, 0] - R0['costs'][:, 0]).max(-1)                          # (70, 30): first round where the costs differ
print('RES first differing round, per run:', [int(np.argmax(x > 0)) if (x > 0).any() else -1 for x in d], flush=True)
np.savez_compressed('out/e51_footprints/repeat_check.npz', d=d)
