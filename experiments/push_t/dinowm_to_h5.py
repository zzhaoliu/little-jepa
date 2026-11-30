"""Convert DINO-WM Push-T episodes to LeWM's HDF5 format (E50 held-out evaluation, 2026-11-28).

Run with LeWM's environment:
    ~/Projects/le-wm/.venv/bin/python experiments/push_t/dinowm_to_h5.py
Input: ~/.stable_worldmodel/dinowm_download/pusht_noise/ (DINO-WM's pusht_noise.zip, from osf.io,
sha256 442f5dee...; train/ = LeWM's training set exactly, val/ = 21 episodes LeWM never saw).
Output (in ~/.stable_worldmodel/datasets/):
    pusht_dinowm_val.h5        the 21 val episodes
    pusht_dinowm_trainctl.h5   21 random TRAIN episodes (seed 0), converted the same way: the
                               control, so "unseen vs seen" is the only difference
Mapping (checked against LeWM's own rows on train episodes 0 and 1): action = rel_actions / 100
(exact), state = states (5) + velocities (2) (max diff 1.5e-5), proprio = state[0, 1, 5, 6],
pixels = the episode video decoded with OpenCV (LeWM's rows differ by 0.28 / 255 on average: a
different decoder; latents move by about a quarter of one move's change, hence the control set).
The .pkl files are opened with an unpickler that only allows NumPy scalars.
"""
import pickle
import zipfile
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

ROOT = Path.home() / '.stable_worldmodel'
SRC = ROOT / 'dinowm_download/pusht_noise'
ZIP = ROOT / 'dinowm_download/pusht_noise.zip'


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {('numpy.core.multiarray', 'scalar'), ('numpy', 'dtype')}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'blocked {module}.{name}')


def load_split(split):
    d = SRC / split
    lengths = np.array([int(x) for x in SafeUnpickler(open(d / 'seq_lengths.pkl', 'rb')).load()])
    load = lambda n: torch.load(d / n, weights_only=True).numpy()
    return lengths, load('states.pth'), load('velocities.pth'), load('rel_actions.pth')


def read_video(path):
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, x = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
    return np.stack(frames)


def write(out, split, episodes):
    lengths, states, vel, act = load_split(split)
    if split == 'train':                                        # extract only the videos needed
        with zipfile.ZipFile(ZIP) as z:
            for e in episodes:
                z.extract(f'pusht_noise/train/obses/episode_{e:03d}.mp4', SRC.parent)
    cols = {k: [] for k in ('pixels', 'action', 'state', 'proprio', 'episode_idx', 'step_idx')}
    for i, e in enumerate(episodes):
        n = lengths[e]
        px = read_video(SRC / split / 'obses' / f'episode_{e:03d}.mp4')[:n]
        assert len(px) == n, (e, len(px), n)
        st = np.concatenate([states[e, :n], vel[e, :n]], 1).astype(np.float32)
        cols['pixels'].append(px); cols['state'].append(st)
        cols['action'].append((act[e, :n] / 100).astype(np.float32))
        cols['proprio'].append(st[:, [0, 1, 5, 6]])
        cols['episode_idx'].append(np.full(n, i, np.int64)); cols['step_idx'].append(np.arange(n, dtype=np.int64))
    ep_len = np.array([lengths[e] for e in episodes], np.int32)
    with h5py.File(out, 'w') as f:
        for k, v in cols.items():
            v = np.concatenate(v)
            f.create_dataset(k, data=v, chunks=(100, *v.shape[1:]) if k == 'pixels' else None)
        f.create_dataset('ep_len', data=ep_len)
        f.create_dataset('ep_offset', data=np.concatenate([[0], np.cumsum(ep_len)[:-1]]).astype(np.int64))
    print(f'{out.name}: {len(episodes)} episodes, {ep_len.sum()} rows, source {split} episodes {list(episodes)[:8]}...')


def main():
    write(ROOT / 'datasets/pusht_dinowm_val.h5', 'val', range(21))
    n_train = len(load_split('train')[0])
    ctl = np.sort(np.random.default_rng(0).choice(n_train, 21, replace=False))
    write(ROOT / 'datasets/pusht_dinowm_trainctl.h5', 'train', ctl)


if __name__ == '__main__':
    main()
