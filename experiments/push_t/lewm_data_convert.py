"""E52 data: LeWM's Push-T training frames in OUR format, plus a look at both datasets (2026-12-08).
Run with LeWM's environment (it has h5py + hdf5plugin; ours does not):
    ~/Projects/le-wm/.venv/bin/python experiments/push_t/lewm_data_convert.py
Reads (never modifies) ~/.stable_worldmodel/datasets/pusht_expert_train.h5 (LeWM's data config: config/train/data/pusht.yaml)
and pusht_dinowm_val.h5 (21 demonstrations LeWM never saw). Writes out/cache/pusht/:
  lewm_train_30k.npz  random training episodes (seed 0) until >= 30,000 moves (ours: 600 x 50 = 30,000)
  lewm_val21.npz      the 21 val demonstrations (probe test set: unseen by the probe and the world model)
each: list-like arrays per episode -> frames uint8 (n, 3, 64, 64), actions (n-1, 2) in world units, states (n, 7) in OUR
order [pusher x, y, vx, vy, T x, T y, T angle], plus episode index and demonstration (= episode // 101).
Resize: 224 -> 64 with area averaging (OpenCV INTER_AREA). Also writes out/e52/look_frames.png, look_angles.png and prints stats.
"""
from pathlib import Path
import cv2, h5py, hdf5plugin  # noqa: F401
import numpy as np

H = Path.home() / '.stable_worldmodel/datasets'; C = Path('out/cache/pusht'); O = Path('out/e52')
ORDER = [0, 1, 5, 6, 2, 3, 4]                       # LeWM [px, py, Tx, Ty, a, vx, vy] -> ours [px, py, vx, vy, Tx, Ty, a]


def take(path, eps):
    f = h5py.File(path, 'r'); off, ln = f['ep_offset'][:], f['ep_len'][:]
    out = dict(frames=[], actions=[], states=[], episode=[], length=[])
    for e in eps:
        r = slice(off[e], off[e] + ln[e]); px = f['pixels'][r]
        out['frames'].append(np.stack([cv2.resize(x, (64, 64), interpolation=cv2.INTER_AREA) for x in px]).transpose(0, 3, 1, 2))
        out['actions'].append(f['action'][r][:-1] * 100.0)    # row t = the move from frame t to t+1; the last has no next frame
        out['states'].append(f['state'][r][:, ORDER]); out['episode'].append(e); out['length'].append(ln[e])
    return dict(frames=np.concatenate(out['frames']), actions=np.concatenate(out['actions']), states=np.concatenate(out['states']),
                episode=np.array(out['episode']), length=np.array(out['length']))


def main():
    ln = h5py.File(H / 'pusht_expert_train.h5', 'r')['ep_len'][:]
    order = np.random.default_rng(0).permutation(len(ln)); k = np.searchsorted(np.cumsum(ln[order] - 1), 30000) + 1
    tr = take(H / 'pusht_expert_train.h5', np.sort(order[:k])); va = take(H / 'pusht_dinowm_val.h5', range(21))
    np.savez(C / 'lewm_train_30k.npz', **tr); np.savez(C / 'lewm_val21.npz', **va)
    print(f'RES train: {k} episodes from {len(np.unique(tr["episode"] // 101))} demonstrations, {len(tr["actions"]) - 0} rows of moves '
          f'(moves {int((tr["length"] - 1).sum())}), frames {tr["frames"].shape} {tr["frames"].dtype} | val: 21 episodes, {len(va["frames"])} frames')
    print(f'RES LeWM moves (world units): |move| median {np.median(np.linalg.norm(tr["actions"], axis=1)):.1f}, max per axis {np.abs(tr["actions"]).max(0).round(1)}')


if __name__ == '__main__':
    main()
