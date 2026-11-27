"""E50 part 2: does LeWM's released Push-T latent encode the T angle? (2026-11-27)

Run with LeWM's environment (not ours):
    ~/Projects/le-wm/.venv/bin/python experiments/push_t/lewm_angle_probe.py
Writes out/e50_lewm_probe.json.

Data: LeWM's training set (~/.stable_worldmodel/datasets/pusht_expert_train.h5). 400 random
episodes (seed 0), every 5th frame. Split BY EPISODE: 320 to fit the probe, 80 to test it.
Frames are preprocessed exactly as their eval.py does (scale to [0, 1], ImageNet mean/std).
Features: the encoder's CLS vector (192) and z = projector(CLS) (192), the latent the predictor
and the planning cost use. Targets (true state): T angle as (cos, sin), T x, y, pusher x, y.
Probes: linear (ridge, penalty picked by cross-validation on the fit episodes) and a small MLP
(2 x 256), both on standardised features. Angle error: |atan2(sin^, cos^) - true angle|.
Control: the same architecture with random weights (never trained).
Rule (E50 item 4, set 2026-11-26): the angle is learned if the LINEAR probe reaches R^2 >= 0.9
(mean over cos and sin) on the test episodes.
"""
import json
import time
from pathlib import Path

import hdf5plugin  # noqa: F401  (registers the compression filter of the pixels)
import h5py
import numpy as np
import torch
from hydra.utils import instantiate
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import stable_worldmodel as swm

DATA = Path.home() / '.stable_worldmodel/datasets/pusht_expert_train.h5'
N_EP, EVERY, TEST_FRAC, SEED, DEV = 400, 5, 0.2, 0, 'mps'
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)      # ImageNet stats, as their eval
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
NAMES = ['cos T angle', 'sin T angle', 'T x', 'T y', 'pusher x', 'pusher y']


def load_frames():
    f = h5py.File(DATA, 'r')
    off, length = f['ep_offset'][:], f['ep_len'][:]
    eps = np.sort(np.random.default_rng(SEED).choice(len(off), N_EP, replace=False))
    px, st, ep_of = [], [], []
    for e in eps:
        rows = slice(off[e], off[e] + length[e], EVERY)
        px.append(f['pixels'][rows]); st.append(f['state'][rows]); ep_of += [e] * len(st[-1])
    return np.concatenate(px), np.concatenate(st), np.array(ep_of), eps


@torch.no_grad()
def features(model, px, batch=128):
    cls, z = [], []
    for i in range(0, len(px), batch):
        x = torch.from_numpy(px[i:i + batch]).permute(0, 3, 1, 2).float() / 255.0
        x = ((x - MEAN) / STD).to(DEV)
        c = model.encoder(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        cls.append(c.cpu()); z.append(model.projector(c).cpu())
    return torch.cat(cls).numpy(), torch.cat(z).numpy()


def targets(state):
    a = state[:, 4]
    return np.stack([np.cos(a), np.sin(a), state[:, 2], state[:, 3], state[:, 0], state[:, 1]], 1)


def probe(X_fit, Y_fit, X_test, Y_test):
    sx, sy = StandardScaler().fit(X_fit), StandardScaler().fit(Y_fit)
    Xf, Xt, Yf = sx.transform(X_fit), sx.transform(X_test), sy.transform(Y_fit)
    out = {}
    for kind, reg in [('linear', RidgeCV(alphas=np.logspace(-3, 4, 15))),
                      ('mlp', MLPRegressor(hidden_layer_sizes=(256, 256), early_stopping=True, max_iter=500, random_state=0))]:
        P = sy.inverse_transform(reg.fit(Xf, Yf).predict(Xt))
        r2 = 1 - ((P - Y_test) ** 2).sum(0) / ((Y_test - Y_test.mean(0)) ** 2).sum(0)
        err = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(P[:, 1], P[:, 0]) - np.arctan2(Y_test[:, 1], Y_test[:, 0]))))))
        out[kind] = dict(r2={n: round(float(v), 3) for n, v in zip(NAMES, r2)},
                         angle_r2=round(float(r2[:2].mean()), 3),
                         angle_err_median_deg=round(float(np.median(err)), 1),
                         angle_err_p90_deg=round(float(np.percentile(err, 90)), 1))
    return out


def main():
    t0 = time.time()
    px, state, ep_of, eps = load_frames()
    test_eps = set(np.random.default_rng(SEED + 1).choice(eps, int(TEST_FRAC * N_EP), replace=False))
    test = np.isin(ep_of, list(test_eps))
    Y = targets(state)
    print(f'{len(px)} frames from {N_EP} episodes ({test.sum()} test frames from {len(test_eps)} episodes); '
          f'loaded in {time.time() - t0:.0f} s', flush=True)

    trained = swm.wm.utils.load_pretrained('pusht/lewm')
    cfg = json.loads((Path.home() / '.stable_worldmodel/checkpoints/models--pusht--lewm/config.json').read_text())
    torch.manual_seed(0)
    untrained = instantiate(cfg)
    results = {'n_frames': int(len(px)), 'n_test_frames': int(test.sum())}
    for name, model in [('trained', trained), ('untrained (random weights)', untrained)]:
        model = model.to(DEV).eval()
        cls, z = features(model, px)
        for feat, X in [('CLS', cls), ('z', z)]:
            r = probe(X[~test], Y[~test], X[test], Y[test])
            results[f'{name} / {feat}'] = r
            for kind in ('linear', 'mlp'):
                q = r[kind]
                print(f'{name:27s} {feat:3s} {kind:6s} | angle R^2 {q["angle_r2"]:6.3f}  median error '
                      f'{q["angle_err_median_deg"]:5.1f} deg (90%: {q["angle_err_p90_deg"]:5.1f}) | '
                      f'T x,y {q["r2"]["T x"]:.3f} {q["r2"]["T y"]:.3f} | pusher {q["r2"]["pusher x"]:.3f} '
                      f'{q["r2"]["pusher y"]:.3f}', flush=True)
    Path('out').mkdir(exist_ok=True)
    Path('out/e50_lewm_probe.json').write_text(json.dumps(results, indent=1))
    print(f'done in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
