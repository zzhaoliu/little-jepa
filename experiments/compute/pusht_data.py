"""Rebuild our Push-T data caches from their seeds (no upload needed: the explorer is deterministic).
Same recipe as `experiments/push_t/pusht_wm_curve.py` data(): train = explore_s0 (600 episodes x 50 moves, seed 0),
held out = held_s777 (400 x 11 moves, seed 777). Skips a file that already exists.
Prints a fingerprint (md5 of the frames, states and actions arrays) per file: the same seed must give the same
fingerprint on the Mac and on the cloud machine (the .npz file bytes differ, because zip stores a timestamp).
Run: PYTHONPATH=. python experiments/compute/pusht_data.py   (about 45 s for explore_s0 on the M1's CPU)"""
import os, time, hashlib, numpy as np
from jepa.worlds.push_t import PushTWorld
from jepa.data.push_t import explore

C = "out/cache/pusht"


def fingerprint(d):
    h = hashlib.md5()
    for k in ("frames", "states", "actions"):
        h.update(np.ascontiguousarray(d[k]).tobytes())
    return h.hexdigest()


def main():
    os.makedirs(C, exist_ok=True)
    for name, n, length, seed in (("explore_s0", 600, 50, 0), ("held_s777", 400, 11, 777)):
        path = f"{C}/{name}.npz"
        if os.path.exists(path):
            d = dict(np.load(path)); how = "found"
        else:
            t = time.time(); d = explore(PushTWorld(seed=seed), n, length=length, seed=seed); np.savez(path, **d)
            how = f"built in {time.time() - t:.0f} s"
        print(f"RES {name}: {how}; frames {d['frames'].shape}; fingerprint {fingerprint(d)}", flush=True)
        del d


if __name__ == "__main__":
    main()
