"""E53, item 7 (2026-12-08, the learner: go): does LeWM's SIGReg STRENGTH bring the T angle in?
One change from E48's "LeWM's latent" (D 192, BatchNorm projector 2048, 1024 directions): our SIGReg at lam 0.1 -> LeWM's
SIGReg (x batch size, per time step) at weight 0.09, with batch 128 (LeWM's batch, which is part of its strength: at
batch 128 this acts like our lam about 12). Kept: 64 px CNN width 16, our HistPredictor (history 2), our explore data,
Adam 3e-4, clip 1, frameskip 1, seed 0.
Rule (E52's): linear angle R^2 on our held-out trajectories every 2k steps; >= 0.5 by 10k: strength implicated (stop);
< 0.2 at 20k: ruled out; in between: report and wait. Also reported: pusher position R^2, dims used (participation ratio).
resume (2026-12-08, the learner): continue the 20k checkpoint to 40k (weights only were saved: Adam restarts its moments;
new data order, rng seed 1). Rule set before: R^2 >= 0.6 at 40k: strength + length enough; < 0.45: plateau; between: report.
Run: PYTHONPATH=. .venv/bin/python experiments/push_t/e53_sigreg.py memtest|run|resume"""
import sys, time, json, subprocess, numpy as np, torch
sys.path.insert(0, "experiments/push_t")
from e52_data import ours_sets, probe, zs, dev, T, C
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from jepa.models.world_model import WorldModel
from jepa.data.push_t import windows, prefetch


def extra(wm, fit_f, fit_s, test_f, test_s):
    """Pusher position R^2 (linear, same probe recipe) and dims used (participation ratio of z on the test frames)."""
    zf, zt = zs(wm, fit_f), zs(wm, test_f)
    p = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15))).fit(zf, fit_s[:, :2]).predict(zt)
    Y = test_s[:, :2]; r2 = 1 - ((p - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    ev = np.linalg.eigvalsh(np.cov(zt.T.astype(np.float64)))
    return float(r2.mean()), float(ev.sum() ** 2 / (ev ** 2).sum())


def swap():
    return subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()


def model():
    torch.manual_seed(0)
    return WorldModel(device=dev, D=192, head="bn", head_hidden=2048, n_dirs=1024, sigreg_kind="lewm", lam=0.09)


def main():
    tr, P = ours_sets()
    if sys.argv[1] == "memtest":                                 # 50 steps at batch 64: memory and speed before the real run
        print("swap before:", swap(), flush=True)
        wm = model(); it = windows(tr, 64, rng=np.random.default_rng(0)); t0 = time.time()
        for s in range(50):
            f, m = (T(x) for x in next(it)); wm.step(f, m, stats=False)
        torch.mps.synchronize()
        print(f"RES memtest: {(time.time() - t0) / 50:.3f} s per step at batch 64; GPU driver memory "
              f"{torch.mps.driver_allocated_memory() / 2**30:.2f} GB; swap after: {swap()}", flush=True)
        return

    he = dict(np.load(C + "held_s777.npz"))
    S = (tr["frames"][:, ::5].reshape(-1, 3, 64, 64), tr["states"][:, ::5].reshape(-1, tr["states"].shape[-1]),
         he["frames"].reshape(-1, 3, 64, 64), he["states"].reshape(-1, he["states"].shape[-1]))
    wm = model(); out, t0 = [], time.time()
    resume = sys.argv[1] == "resume"; first, last = (20001, 40000) if resume else (1, 20000)
    if resume:
        ck = torch.load(f"{C}e53_sigreg_20000_seed0.pt", map_location=dev); wm.enc.load_state_dict(ck["enc"]); wm.pred.load_state_dict(ck["pred"])
    it = prefetch(windows(tr, 128, rng=np.random.default_rng(1 if resume else 0)))
    for s in range(first, last + 1):
        f, m = (T(x) for x in next(it)); L = wm.step(f, m, stats=(s % 2000 == 0))
        if s == first + 199:
            torch.mps.synchronize(); print(f"RES speed: {(time.time() - t0) / 200:.3f} s per step; swap {swap()}", flush=True)
        if s % 2000 == 0:
            r2, e = probe(wm, *P); pr2, dims = extra(wm, *S)
            out.append(dict(step=s, r2=r2, err=e, pusher_r2=pr2, dims=dims, mse=L["mse"], sigreg=L["sigreg"], t=time.time() - t0))
            print(f"RES step {s}: angle R2 {r2:.3f}, median error {e:.0f} deg | pusher R2 {pr2:.2f} | dims used {dims:.1f} | "
                  f"mse {L['mse']:.5f} sigreg {L['sigreg']:.3f} | {time.time() - t0:.0f} s", flush=True)
            json.dump(out, open("out/e52/curve_sigreg" + ("_40k" if resume else "") + ".json", "w"))
            if resume:
                verdict = ("LENGTH ENOUGH" if r2 >= 0.6 else "PLATEAU" if r2 < 0.45 else None) if s == last else None
            else:
                verdict = "STRENGTH IMPLICATED" if r2 >= 0.5 and s <= 10000 else "STRENGTH RULED OUT" if s == 20000 and r2 < 0.2 else None
            if verdict or s == last:
                print(f"RES stop at {s}: {verdict or 'in between: report and wait'}", flush=True)
                torch.save(dict(enc=wm.enc.state_dict(), pred=wm.pred.state_dict()), f"{C}e53_sigreg_{s}_seed0.pt"); break


if __name__ == "__main__":
    main()
