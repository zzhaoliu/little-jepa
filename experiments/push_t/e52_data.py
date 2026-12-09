"""E52: is the training DATA why our Push-T latent lacks the T angle? (2026-12-08) Rule and design: PUSH-T.md E52.
  baseline  probe the saved bring-up checkpoints (our data, E47) with E52's probe: no retraining
  train     our WorldModel, unchanged (bring-up settings, seed 0), on LeWM's frames (out/cache/pusht/lewm_train_30k.npz),
            probe every 2k steps; stops by the learner's rule: R^2 >= 0.5 by 10k (data implicated), < 0.2 at 20k (ruled out)
Probe: linear (ridge, penalty by cross-validation) from z to (cos, sin) of the T angle; R^2 = mean of the two; plus median
angle error (deg). Fit on every 5th frame of the model's own training episodes; tested on episodes it never saw (ours: the
400 held-out trajectories; LeWM's: DINO-WM's 21 val demonstrations, unseen by model and probe).
Run: PYTHONPATH=. .venv/bin/python experiments/push_t/e52_data.py baseline|train"""
import sys, time, json, numpy as np, torch
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from jepa.models.world_model import WorldModel
from jepa.data.push_t import windows, split_episodes
from jepa.tools.device import pick

dev = pick()  # (2026-12-09) was "mps" if available else "cpu": on a cloud machine that silently picked the CPU
C = "out/cache/pusht/"
T = lambda x: torch.from_numpy(np.asarray(x, np.float32)).to(dev)


def zs(wm, frames):
    wm.train_mode(False)
    with torch.no_grad():
        return torch.cat([wm.enc(T(frames[k:k + 500] / 255.0)) for k in range(0, len(frames), 500)]).cpu().numpy()


def probe(wm, fit_f, fit_a, test_f, test_a):
    y = lambda a: np.column_stack([np.cos(a), np.sin(a)])
    p = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15))).fit(zs(wm, fit_f), y(fit_a)).predict(zs(wm, test_f))
    Y = y(test_a); r2 = 1 - ((p - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    err = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(p[:, 1], p[:, 0]) - test_a)))))
    return float(r2.mean()), float(np.median(err))


def ours_sets():
    tr, he = dict(np.load(C + "explore_s0.npz")), dict(np.load(C + "held_s777.npz"))
    return tr, (tr["frames"][:, ::5].reshape(-1, 3, 64, 64), tr["states"][:, ::5, 6].ravel(),
                he["frames"].reshape(-1, 3, 64, 64), he["states"][:, :, 6].ravel())


def lewm_sets():
    tr, va = dict(np.load(C + "lewm_train_30k.npz")), dict(np.load(C + "lewm_val21.npz"))
    return tr, (tr["frames"][::5], tr["states"][::5, 6], va["frames"], va["states"][:, 6])


def main():
    if sys.argv[1] == "baseline":
        _, P = ours_sets()
        for ck in ("bringup_seed0.pt", "bringup_30000_seed0.pt"):
            wm = WorldModel(device=dev); s = torch.load(C + ck, map_location=dev); wm.enc.load_state_dict(s["enc"])
            r2, e = probe(wm, *P); print(f"RES baseline {ck}: angle R2 {r2:.3f}, median error {e:.0f} deg", flush=True)
        return

    tr, P = lewm_sets(); out, t0 = [], time.time()
    torch.manual_seed(0); wm = WorldModel(device=dev)
    it = windows(split_episodes(tr), 256, rng=np.random.default_rng(0))
    for s in range(1, 20001):
        f, m = (T(x) for x in next(it)); L = wm.step(f, m)
        if s == 200:
            print(f"RES speed: {(time.time() - t0) / 200:.3f} s per step", flush=True)
        if s % 2000 == 0:
            r2, e = probe(wm, *P); out.append(dict(step=s, r2=r2, err=e, mse=L["mse"], sigreg=L["sigreg"], t=time.time() - t0))
            print(f"RES step {s}: angle R2 {r2:.3f}, median error {e:.0f} deg | mse {L['mse']:.5f} sigreg {L['sigreg']:.4f} | {time.time() - t0:.0f} s", flush=True)
            json.dump(out, open("out/e52/curve_lewm_data.json", "w"))
            verdict = "DATA IMPLICATED" if r2 >= 0.5 and s <= 10000 else "DATA RULED OUT" if s == 20000 and r2 < 0.2 else None
            if verdict or s == 20000:
                print(f"RES stop at {s}: {verdict or 'in between: report and wait'}", flush=True)
                torch.save(dict(enc=wm.enc.state_dict(), pred=wm.pred.state_dict()), f"{C}e52_lewm_data_{s}_seed0.pt"); break


if __name__ == "__main__":
    main()
