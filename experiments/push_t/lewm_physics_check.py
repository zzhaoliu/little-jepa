"""E51 check: does the Push-T simulator give the same result for the same start and the same moves? CPU only.
Replays the recorded moves (out/e51_footprints/val_seed1_chunk2.npz) from the dataset start, several ways."""
import sys
import numpy as np
import stable_worldmodel as swm
from lewm_heldout_eval import CALLABLES, GAP, SETS, load
R = np.load('out/e51_footprints/val_seed1_chunk2.npz'); ds = load(SETS['val']); st = ds.get_col_data('state')
o = ds.offsets[R['ep']] + R['start']; N = 70
mk = lambda: swm.World('swm/PushT-v1', num_envs=1, max_episode_steps=100, image_shape=(224, 224))
def play(env, i, T=25, reset=True):
    if reset: env.reset(seed=0)
    u = env.unwrapped; u._set_state(st[o[i]]); u._set_goal_state(st[o[i] + GAP]); out = [u._get_obs()]; c = [0]
    for t in range(min(T, int(R['end'][i]))):
        u.step(R['action'][i, t]); out.append(u._get_obs()); c.append(u.n_contact_points)
    return np.array(out), np.array(c)
w = mk(); w.reset(seed=0); env = w.envs.envs[0]
def cmp(name, A, B):
    d = [np.abs(a - b).max(1) for a, b in zip(A, B)]; bad = [x for x in d if x.max() > 0]
    print(f'RES {name}: runs that differ {len(bad)}/{N}; final difference (u): median {np.median([x[-1] for x in bad]) if bad else 0:.2g}, max {max([x[-1] for x in bad], default=0):.3g}', flush=True)
    return d
P = lambda reset=True, e=env: [play(e, i, reset=reset)[0] for i in range(N)]
A = P(); B = P(); cmp('same env, reset each run, pass 1 vs pass 2', A, B)
w2 = mk(); w2.reset(seed=0); C = P(e=w2.envs.envs[0]); cmp('another env in the same process', A, C)
D = P(reset=False); cmp('same env, no reset between runs', A, D)
E = [play(env, i)[0] for i in range(N)][:]; cmp('pass 3 of the same env', A, E)
d = cmp('replay vs the recorded states (25 moves)', A, [np.nan_to_num(R['state'][i, :len(A[i])]).astype(float) for i in range(N)])
con = [play(env, i)[1] for i in range(N)]
first = [(int(np.argmax(x > 1e-3)), int(np.argmax(c > 0)) if (c > 0).any() else -1) for x, c in zip(d, con) if x.max() > 1e-3]
print('RES (first move with a >0.001 difference, first contact move):', first[:25], flush=True)

# Part 2: evaluate() resets with seed None (a random start, then _set_state overwrites it). Does the leftover matter?
def after(env, i, seed):
    env.reset(seed=seed); u = env.unwrapped
    pre = (*u.block.position, u.block.angle, *u.agent.position)
    u._set_state(st[o[i]]); u._set_goal_state(st[o[i] + GAP])
    return u, pre
def traj(env, i, seed):
    u, _ = after(env, i, seed); out = [np.r_[u._get_obs(), u.block.velocity, u.block.angular_velocity]]
    for t in range(min(25, int(R['end'][i]))):
        u.step(R['action'][i, t]); out.append(np.r_[u._get_obs(), u.block.velocity, u.block.angular_velocity])
    return np.array(out)
Z = [[traj(env, i, s) for i in range(N)] for s in range(5)]
for s in range(1, 5):
    d0 = np.array([np.abs(Z[0][i][0] - Z[s][i][0]) for i in range(N)]); de = np.array([np.abs(Z[0][i][-1][:5] - Z[s][i][-1][:5]).max() for i in range(N)])
    print(f'RES reset seed {s} vs 0: right after _set_state, runs differing {int((d0.max(1) > 0).sum())}/{N} '
          f'(block velocity/spin differ {int((d0[:, 7:].max(1) > 0).sum())}, pose differ {int((d0[:, :5].max(1) > 0).sum())}, pose max {d0[:, :5].max():.2g} u); '
          f'after 25 moves: differ {int((de > 0).sum())}, over 1 u {int((de > 1).sum())}, over 5 u {int((de > 5).sum())}, max {de.max():.3g}', flush=True)

# Part 3: exactly evaluate()'s reset (seed None), repeated; and does the start pose differ between resets at all?
for s in (None, None, None, 1, 2):
    pre = [after(env, i, s)[1] for i in range(3)]; print('RES reset', s, 'start pose of runs 0-2 before _set_state:', np.round([p[0] for p in pre], 1).tolist(), flush=True)
Z = [[traj(env, i, None) for i in range(N)] for _ in range(5)]
for s in range(1, 5):
    d0 = np.array([np.abs(Z[0][i][0] - Z[s][i][0]) for i in range(N)]); de = np.array([np.abs(Z[0][i][-1][:5] - Z[s][i][-1][:5]).max() for i in range(N)])
    print(f'RES None reset {s} vs None reset 0: after _set_state differing {int((d0.max(1) > 0).sum())}/{N} (velocity/spin {int((d0[:, 7:].max(1) > 0).sum())}, '
          f'pose {int((d0[:, :5].max(1) > 0).sum())}, pose max {d0[:, :5].max():.2g}, spin max {d0[:, 9].max():.2g}, block speed max {d0[:, 7:9].max():.2g}); '
          f'end: differ {int((de > 0).sum())}, over 1 u {int((de > 1).sum())}, over 5 u {int((de > 5).sum())}, max {de.max():.3g}', flush=True)
