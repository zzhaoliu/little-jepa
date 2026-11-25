"""Look (no rule): the standard learning curve (jepa/tools/diagnostics.py) on the default world model,
Two-Room seed 0, WM_STEPS (48k) steps. Shows one-step and 10-step held-out error, each with a
fitted trend over the raw checkpoints, the train/held-out gap and the z spread.
(First version, E41: the 3k-step run was still improving, last quarter -16%.)
Run: PYTHONPATH=. python experiments/two_room/learning_curve_check.py   -> out/learning_curve_check.png"""
import json, numpy as np, torch
from jepa.data.random_walks import data_maker, batches
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent, WM_STEPS
from jepa.tools.diagnostics import WorldModelReport, HELD_PUSHES
from experiments.two_room.two_room_r0 import TR
torch.set_num_threads(8)

torch.manual_seed(0)
world = TR(seed=0)
frames, pushes, _ = data_maker(world, 30000)
agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
hf, hp, _ = data_maker(TR(seed=777), 5000, n_pushes=HELD_PUSHES)    # held out, never trained on
rep = WorldModelReport(agent, hf, hp, every=WM_STEPS // 24)
agent.train(batches(frames, pushes, batch_size=256), steps=WM_STEPS, verbose=False, on_step=rep.on_step, log=rep.log)
out = rep.finish("out/learning_curve_check.png", title=f"Two-Room world model, seed 0, {WM_STEPS} steps")
for row in out["rows"]:
    print("step %6d  train %.5f  held 1-step %.5f  1-step/var %.4f  spread %.3f  10-step/var %.4f" % tuple(row))
print(f"trend over last quarter: 1-step {out['change1']:+.1%}, 10-step {out['changeK']:+.1%}; gap {out['gap']:.2f}")
json.dump(out, open("out/learning_curve_check.json", "w"))
