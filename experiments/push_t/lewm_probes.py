"""E51 step 2: probes that read the five state variables from LeWM's z, and how far to trust them (2026-12-01).
Run: ~/Projects/le-wm/.venv/bin/python experiments/push_t/lewm_probes.py    -> out/e51_probes.pkl, printed table
Fit: 4 random replays of each demonstration that is NOT in the control set (the control's 21 demonstrations are the test),
every 5th frame, STORED frames. 'mlp' (2 x 256) and 'linear' (ridge) on z.
Test, per quantity in real units, on frames of demonstrations the probe never saw:
  stored  = the frame each run starts from (a stored dataset frame)
  live    = frames the simulator rendered during LeWM's runs (t = 5, 10, ...), i.e. where the agent actually goes
"""
import pickle
from pathlib import Path
import hdf5plugin  # noqa: F401
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import stable_worldmodel as swm
from lewm_angle_probe import DATA, DEV, features, targets
from lewm_angle_probe_by_demo import frames

F = Path('out/e51_footprints')
rng = np.random.default_rng(0)
ctl = set((np.sort(np.random.default_rng(0).choice(18685, 21, replace=False)) // 101).tolist()); assert len(ctl) == 21
demos = [d for d in range(185) if d not in ctl]
eps = np.sort(np.concatenate([d * 101 + rng.choice(101, 4, replace=False) for d in demos]))
m = swm.wm.utils.load_pretrained('pusht/lewm').to(DEV).eval()
X, Y = [], []
for part in np.array_split(eps, 8):
    px, st, _ = frames(DATA, part); X.append(features(m, px)[1]); Y.append(targets(st)); print('RES', len(px), flush=True)
X, Y = np.concatenate(X), np.concatenate(Y); sy = StandardScaler().fit(Y)
P = {'linear': make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15))).fit(X, sy.transform(Y)),
     'mlp': make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 256), early_stopping=True, max_iter=500, random_state=0)).fit(X, sy.transform(Y))}
pickle.dump(dict(probes=P, sy=sy), open('out/e51_probes.pkl', 'wb'))
for n in ('control', 'val'):
    R = [np.load(F / f'{n}_seed{s}_chunk{c}.npz') for s in range(3) for c in range(3)]
    z = np.concatenate([r['z'] for r in R]); st = np.concatenate([r['state'] for r in R])
    for tag, sel in (('stored', [0]), ('live', range(5, 51, 5))):
        a, b = z[:, sel].reshape(-1, 192), st[:, sel].reshape(-1, 7); ok = ~np.isnan(a[:, 0]); a, b = a[ok], b[ok]
        for kind in P:
            q = sy.inverse_transform(P[kind].predict(a)); t = targets(b)
            ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(q[:, 1], q[:, 0]) - b[:, 4])))))
            T, p = np.linalg.norm(q[:, 2:4] - t[:, 2:4], axis=1), np.linalg.norm(q[:, 4:6] - t[:, 4:6], axis=1)
            f = lambda v: f'median {np.median(v):.1f}, 90% {np.percentile(v, 90):.1f}'
            print(f'RES {n:7s} {tag:6s} {kind:6s} n={len(a)} | angle deg {f(ang)} | T pos u {f(T)} | pusher u {f(p)}', flush=True)
print(f'RES fit frames {len(X)}')
