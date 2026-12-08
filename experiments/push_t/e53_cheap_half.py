"""E53, revised (2026-12-08, the learner: bisect): LeWM's recipe EXCEPT the encoder and training length, on our setup.
Changed together (items 2-7 of the E53 bisection table): LeWM's predictor (causal AdaLN transformer + action Embedder +
pred_proj); history 3 with the loss on all 3 targets; D 192 with LeWM's BatchNorm projector (head "bn", 2048); LeWM's SIGReg
(ported, 1024 directions, weight 0.09); AdamW lr 5e-5, weight decay 1e-3; frameskip 5 (frames 5 moves apart, moves in blocks of 5).
Kept: our 64 px CNN encoder (width 16), our explore data (30k moves), batch 256 windows, gradient clip 1, 20k-step budget, seed 0.
Probe and rule as E52 (linear angle probe on our held-out trajectories, every 2k steps).
Run: PYTHONPATH=. .venv/bin/python experiments/push_t/e53_cheap_half.py"""
import sys, time, json, numpy as np, torch
sys.path.insert(0, "experiments/push_t")
from e52_data import ours_sets, probe, dev, T, C
from jepa.models.world_model import WorldModel
from jepa.data.push_t import windows_seq, prefetch

tr, P = ours_sets(); out, t0 = [], time.time()
torch.manual_seed(0)
wm = WorldModel(device=dev, D=192, head="bn", head_hidden=2048, n_dirs=1024, predictor="lewm", fs=5, sigreg_kind="lewm", lam=0.09,
                optim="adamw", lr=5e-5, wd=1e-3)
it = prefetch(windows_seq(tr, 256, n_frames=4, fs=5, rng=np.random.default_rng(0)))
for s in range(1, 20001):
    f, m = (T(x) for x in next(it)); L = wm.step(f, m, stats=(s % 2000 == 0))
    if s == 100:
        torch.mps.synchronize(); print(f"RES speed: {(time.time() - t0) / 100:.3f} s per step", flush=True)
    if s % 2000 == 0:
        r2, e = probe(wm, *P); out.append(dict(step=s, r2=r2, err=e, mse=L["mse"], sigreg=L["sigreg"], t=time.time() - t0))
        print(f"RES step {s}: angle R2 {r2:.3f}, median error {e:.0f} deg | mse {L['mse']:.5f} sigreg {L['sigreg']:.4f} | {time.time() - t0:.0f} s", flush=True)
        json.dump(out, open("out/e52/curve_cheap_half.json", "w"))
        verdict = "CHEAP HALF IMPLICATED" if r2 >= 0.5 and s <= 10000 else "CHEAP HALF RULED OUT" if s == 20000 and r2 < 0.2 else None
        if verdict or s == 20000:
            print(f"RES stop at {s}: {verdict or 'in between: report and wait'}", flush=True)
            torch.save(dict(enc=wm.enc.state_dict(), pred=wm.pred.state_dict()), f"{C}e53_cheap_half_{s}_seed0.pt"); break
