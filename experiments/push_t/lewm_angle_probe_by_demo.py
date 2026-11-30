"""E50 part 2, corrected (2026-11-30): the angle probe, split by DEMONSTRATION.

Run: ~/Projects/le-wm/.venv/bin/python experiments/push_t/lewm_angle_probe_by_demo.py
Why: lewm_angle_probe.py split by episode, but LeWM's 18,685 episodes are 185 demonstrations x 101
replays (consecutive blocks of 101 share length and first state), so its test episodes were replays
of demonstrations the probe was fitted on. Here: 2 random replays of each demonstration, every 5th
frame; fit on 148 demonstrations, test on (A) the other 37 (unseen by the probe, seen by the
encoder) and (B) DINO-WM's 21 val episodes (unseen by both; pusht_dinowm_val.h5).
Same features, probes and rule as before (linear probe on z, angle R^2 >= 0.9).
"""
import json
from pathlib import Path
import hdf5plugin  # noqa: F401
import h5py
import numpy as np
import torch
from hydra.utils import instantiate
import stable_worldmodel as swm
from lewm_angle_probe import DATA, EVERY, DEV, features, targets, probe


def frames(path, eps):
    f = h5py.File(path, 'r'); off, ln = f['ep_offset'][:], f['ep_len'][:]
    px, st, ep = [], [], []
    for e in eps:
        r = slice(off[e], off[e] + ln[e], EVERY)
        px.append(f['pixels'][r]); st.append(f['state'][r]); ep += [e] * len(st[-1])
    return np.concatenate(px), np.concatenate(st), np.array(ep)


def main():
    rng = np.random.default_rng(0)
    eps = np.sort(np.concatenate([d * 101 + rng.choice(101, 2, replace=False) for d in range(185)]))
    px, st, ep = frames(DATA, eps)
    test = np.isin(ep // 101, rng.choice(185, 37, replace=False))
    pv, sv, _ = frames(Path.home() / '.stable_worldmodel/datasets/pusht_dinowm_val.h5', range(21))
    Y, Yv = targets(st), targets(sv)
    print(f'RES fit {(~test).sum()} frames | A {test.sum()} frames, 37 demos | B {len(pv)} frames, 21 demos', flush=True)
    cfg = json.loads((Path.home() / '.stable_worldmodel/checkpoints/models--pusht--lewm/config.json').read_text())
    trained = swm.wm.utils.load_pretrained('pusht/lewm'); torch.manual_seed(0); untrained = instantiate(cfg)
    out = {}
    for name, m in (('trained', trained), ('random weights', untrained)):
        m = m.to(DEV).eval(); F, V = features(m, px), features(m, pv)
        for k, feat in enumerate(('CLS', 'z')):
            for tag, X, T in (('A', F[k][test], Y[test]), ('B', V[k], Yv)):
                r = probe(F[k][~test], Y[~test], X, T); out[f'{name}/{feat}/{tag}'] = r
                for kind, q in r.items():
                    print(f'RES {name:14s} {feat:3s} test {tag} {kind:6s} angle R2 {q["angle_r2"]:.3f} err {q["angle_err_median_deg"]} deg '
                          f'(90%: {q["angle_err_p90_deg"]}) | T {q["r2"]["T x"]} {q["r2"]["T y"]} | pusher {q["r2"]["pusher x"]} {q["r2"]["pusher y"]}', flush=True)
    Path('out/e50_lewm_probe_by_demo.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
