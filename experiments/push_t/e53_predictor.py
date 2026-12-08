"""E53: does LeWM's PREDICTOR make our latent encode the T angle? (2026-12-08) Design and rule: PUSH-T.md E53.
One change from the bring-up baseline: HistPredictor -> LeWM's predictor (jepa/models/lewm_predictor.py: action Embedder,
causal AdaLN-zero transformer, depth 6, pred_proj; history 3, loss on all 3 next-frame targets of a 4-frame window).
Everything else as the baseline: our explore data (30k moves), 64 px CNN encoder width 16, D 16, SIGReg lam 1 (64 directions),
Adam 3e-4, clip 1, batch 256 windows, seed 0. Probe and rule as E52 (linear probe of the angle, our held-out trajectories).
Run: PYTHONPATH=. .venv/bin/python experiments/push_t/e53_predictor.py"""
import sys, time, json, numpy as np, torch
sys.path.insert(0, "experiments/push_t")
from e52_data import ours_sets, probe, dev, T, C
from jepa.models.world_model import WorldModel
from jepa.data.push_t import windows, prefetch

tr, P = ours_sets(); out, t0 = [], time.time()
torch.manual_seed(0); wm = WorldModel(device=dev, predictor="lewm")
it = prefetch(windows(tr, 256, P=3, rng=np.random.default_rng(0)))
for s in range(1, 20001):
    f, m = (T(x) for x in next(it)); L = wm.step(f, m, stats=(s % 2000 == 0))
    if s == 200:
        torch.mps.synchronize(); print(f"RES speed: {(time.time() - t0) / 200:.3f} s per step", flush=True)
    if s % 2000 == 0:
        r2, e = probe(wm, *P); out.append(dict(step=s, r2=r2, err=e, mse=L["mse"], sigreg=L["sigreg"], t=time.time() - t0))
        print(f"RES step {s}: angle R2 {r2:.3f}, median error {e:.0f} deg | mse {L['mse']:.5f} sigreg {L['sigreg']:.4f} | {time.time() - t0:.0f} s", flush=True)
        json.dump(out, open("out/e52/curve_lewm_predictor.json", "w"))
        verdict = "PREDICTOR IMPLICATED" if r2 >= 0.5 and s <= 10000 else "PREDICTOR RULED OUT" if s == 20000 and r2 < 0.2 else None
        if verdict or s == 20000:
            print(f"RES stop at {s}: {verdict or 'in between: report and wait'}", flush=True)
            torch.save(dict(enc=wm.enc.state_dict(), pred=wm.pred.state_dict()), f"{C}e53_lewm_pred_{s}_seed0.pt"); break
