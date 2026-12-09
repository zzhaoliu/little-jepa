"""Evaluate a Push-T world model by planning (jepa/evaluation/push_t.py, LeWM / DINO-WM protocol).
Run: PYTHONPATH=. python experiments/push_t/pusht_eval.py WEIGHTS NAME [D] [head] [head_hidden] [fs]
-> out/pusht_eval_NAME.json"""
import sys, json, time, os, numpy as np, torch
from jepa.models.world_model import WorldModel
from jepa.evaluation.push_t import make_tasks, evaluate

path, name = sys.argv[1], sys.argv[2]
D = int(sys.argv[3]) if len(sys.argv) > 3 else 16
head = sys.argv[4] if len(sys.argv) > 4 else "ln"
hh = int(sys.argv[5]) if len(sys.argv) > 5 else None
fs = int(sys.argv[6]) if len(sys.argv) > 6 else 1  # frameskip (2026-12-08, E53 fs5)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
wm = WorldModel(D=D, head=head, head_hidden=hh, device=dev, fs=fs)
sd = torch.load(path); wm.enc.load_state_dict(sd["enc"]); wm.pred.load_state_dict(sd["pred"])
cache = "out/cache/pusht/eval_tasks.npz"  # 50 tasks with 5 moves of history (2026-11-23)
if not os.path.exists(cache):
    np.savez(cache, **make_tasks(50, seed=4242))
tasks = dict(np.load(cache))
g, s = tasks["goal"], tasks["start"]
print(f"{len(s)} tasks: T moves {np.median(np.linalg.norm(g[:, 4:6] - s[:, 4:6], axis=1)):.0f} u (median) and turns "
      f"{np.median(np.degrees(np.abs(np.angle(np.exp(1j * (g[:, 6] - s[:, 6])))))):.0f} deg between start and goal", flush=True)
t = time.time(); r = evaluate(wm, tasks); r["seconds"] = time.time() - t
print(json.dumps(r, indent=1)); json.dump(r, open(f"out/pusht_eval_{name}.json", "w"))
