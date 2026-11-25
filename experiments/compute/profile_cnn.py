"""Benchmark: one Push-T world-model training step (CNN encoder, 64x64 RGB, batch 256) on CPU
(1 and 4 threads) and on the M1 GPU (MPS), for encoder widths 16 / 32. Run alone.
Run: PYTHONPATH=. python experiments/compute/profile_cnn.py   -> out/profile_cnn.txt"""
import time, numpy as np, torch
from jepa.models.encoders import CNNEncoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.worlds.push_t import PushTWorld
from jepa.data.push_t import explore, windows

d = explore(PushTWorld(seed=0), 40, length=20, seed=0)
lines = []
for width in [16, 32]:
    for dev, th in [("cpu", 1), ("cpu", 4), ("mps", 4)]:
        torch.set_num_threads(th); torch.manual_seed(0)
        enc = CNNEncoder(C=3, D=16, width=width)
        a = Agent(enc, Predictor(16, hidden=256), CEM(), -np.ones(2, np.float32), np.ones(2, np.float32), device=dev)
        it = windows(d, 256)
        batch = next(it)
        fixed = iter(lambda: batch, None)                     # same batch: time the step, not the loader
        a.train(fixed, 3, verbose=False)
        if dev == "mps": torch.mps.synchronize()
        t = time.perf_counter(); a.train(fixed, 20, verbose=False)
        if dev == "mps": torch.mps.synchronize()
        ms = (time.perf_counter() - t) / 20 * 1000
        n = sum(p.numel() for p in enc.parameters())
        lines.append(f"width {width:2d} ({n / 1e6:.2f}M params) {dev}x{th}: {ms:6.1f} ms/step -> 48k steps {ms * 48000 / 60000:5.1f} min")
        print(lines[-1], flush=True)
t = time.perf_counter(); it = windows(d, 256); [next(it) for _ in range(20)]
lines.append(f"loader (cut + convert 256 windows): {(time.perf_counter() - t) / 20 * 1000:.1f} ms/batch"); print(lines[-1])
open("out/profile_cnn.txt", "w").write("\n".join(lines) + "\n")
