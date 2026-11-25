"""Push-T, first world model: learning curve (look, no rule), seed 0.
Data: 600 exploration episodes x 50 moves (30k moves, object-directed explorer, p_poke 0.5).
Held out: 400 separate exploration trajectories of 11 moves (seed 777): one-step and 10-move error.
Model: CNNEncoder width 16, D 16; predictor hidden 256; batch 256; lr 1e-3; M1 GPU, half precision.
Up to 48k steps, a checkpoint every 2000, early stopping with patience 6 (keeps the best weights).
Run: PYTHONPATH=. python experiments/push_t/pusht_wm_curve.py -> out/pusht_wm_curve.png/.json,
     data cached in out/cache/pusht/, weights in out/cache/pusht/wm_seed0.pt"""
import os, json, time, numpy as np, torch
from jepa.models.encoders import CNNEncoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.worlds.push_t import PushTWorld
from jepa.data.push_t import explore, windows, coverage_report, MOVE_SCALE
from jepa.tools.diagnostics import WorldModelReport

C = "out/cache/pusht"; os.makedirs(C, exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else "cpu"


def data(name, n, length, seed):
    path = f"{C}/{name}.npz"
    if os.path.exists(path):
        return dict(np.load(path))
    t = time.time(); d = explore(PushTWorld(seed=seed), n, length=length, seed=seed)
    np.savez(path, **d); print(f"collected {name}: {n} x {length} moves in {time.time() - t:.0f}s", flush=True)
    return d


train = data("explore_s0", 600, 50, 0)
held = data("held_s777", 400, 11, 777)
print(coverage_report(train)[0], flush=True)
hf = held["frames"].astype(np.float32) / 255.0; hp = held["actions"].astype(np.float32) / MOVE_SCALE
torch.manual_seed(0)
agent = Agent(CNNEncoder(C=3, D=16, width=16), Predictor(16, hidden=256), CEM(), -np.ones(2, np.float32),
              np.ones(2, np.float32), device=dev, amp="fp16" if dev == "mps" else None)
rep = WorldModelReport(agent, hf, hp, every=2000, patience=6)
t = time.time()
agent.train(windows(train, 256), 48000, verbose=True, print_every=2000, on_step=rep.on_step, log=rep.log)
out = rep.finish("out/pusht_wm_curve.png", title=f"Push-T world model, CNN width 16, seed 0 ({time.time() - t:.0f}s)")
out["seconds"] = time.time() - t
torch.save(dict(enc=agent.encoder.state_dict(), pred=agent.predictor.state_dict()), f"{C}/wm_seed0.pt")
json.dump(out, open("out/pusht_wm_curve.json", "w"))
for row in out["rows"]:
    print("step %6d  train %.5f  held 1-step %.5f  1-step/var %.4f  spread %.3f  10-step/var %.4f" % tuple(row))
print(f"best step {out['best_step']}; trend last quarter: 1-step {out['change1']:+.1%}, 10-step {out['changeK']:+.1%}; "
      f"gap {out['gap']:.2f}; {out['seconds'] / 60:.0f} min", flush=True)
