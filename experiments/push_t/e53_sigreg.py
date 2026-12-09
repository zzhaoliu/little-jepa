"""E53, item 7 (2026-12-08, the learner: go): does LeWM's SIGReg STRENGTH bring the T angle in?
One change from E48's "LeWM's latent" (D 192, BatchNorm projector 2048, 1024 directions): our SIGReg at lam 0.1 -> LeWM's
SIGReg (x batch size, per time step) at weight 0.09, with batch 128 (LeWM's batch, which is part of its strength: at
batch 128 this acts like our lam about 12). Kept: 64 px CNN width 16, our HistPredictor (history 2), our explore data,
Adam 3e-4, clip 1, frameskip 1, seed 0.
Rule (E52's): linear angle R^2 on our held-out trajectories every 2k steps; >= 0.5 by 10k: strength implicated (stop);
< 0.2 at 20k: ruled out; in between: report and wait. Also reported: pusher position R^2, dims used (participation ratio).
resume (2026-12-08, the learner): continue the 20k checkpoint to 40k (weights only were saved: Adam restarts its moments;
new data order, rng seed 1). Rule set before: R^2 >= 0.6 at 40k: strength + length enough; < 0.45: plateau; between: report.
resume80 (2026-12-08, the learner: run both): the 40k checkpoint on to 80k, rng seed 2, a checkpoint every 10k with the MLP
probe (pusher, T, angle). Rule set before: linear angle R^2 >= 0.8 at 80k: length closes most of the gap to LeWM's 0.875;
pusher MLP R^2 >= 0.95 at 80k: "both rise" supported; < 0.8: strength trades the pusher for the angle.
lowlr (2026-12-08, the learner): the 80k checkpoint for 5k more steps at lr 3e-5 (a tenth), rng seed 3, probe every 1k.
Rule set before: linear angle R^2 at 85k >= the 80k value + 0.03 (the plateau wobbles about +-0.01): the learning-rate
schedule matters (decay would help); otherwise it does not, at this scale.
fs5 (2026-12-08, the learner: A): the E53 setting (LeWM's SIGReg at 0.09, batch 128, D 192) with frameskip 5 (frames 5 moves
apart, moves in blocks of 5), from scratch, 40k steps, rng seed 0; checkpoints every 10k with the MLP probe and the precision
probe (E51's sklearn recipe). Rule set before: at 40k, T position median <= 15 u AND angle median <= 5 deg on the precision
probe: frameskip implicated in LeWM's precision. Control: the E53 40k checkpoint on the same probe (mode precision).
lowlr2 (2026-12-08, the learner: B): the 85k checkpoint for 20k more steps at lr 3e-5, rng seed 4. Rule set before: linear
angle R^2 >= 0.82 at 105k: a low rate keeps helping (slow gain); otherwise not, at this length.
precision CKPT [fs]: the precision probe on one checkpoint.
pred2 (2026-12-09, E53 item 18, the learner: run 3): as pred, but LeWM's optimiser: AdamW 5e-5, weight decay 1e-3, linear
warm-up from 0 over the first 1% of steps (400), then cosine to 0 at 40k (LeWM's LinearWarmupCosineAnnealingLR defaults).
Same rule as pred (precision T <= 15 u AND angle <= 5 deg at 40k); control: pred (Adam 3e-4) and the E53 run.
pred (2026-12-09, the learner: run the LeWM predictor test): the E53 setting (LeWM's SIGReg 0.09, batch 128, D 192, fs 1) with
LeWM's predictor (causal transformer, 6 AdaLN-zero blocks, history 3, 4-frame windows, loss on all 3 next frames), from scratch,
40k steps, rng 0; checkpoints every 10k with the MLP and precision probes. Rule set before: at 40k, precision probe T median
<= 15 u AND angle <= 5 deg: the predictor is implicated in LeWM's precision. Control: E53 fs-1 run at 40k (27.7 u, 9.8 deg)
and at 20k/30k on the same probe. memtest_pred: 50 steps at batch 64 first. No planning: our planner's rollout is for our
predictor only.
Run: PYTHONPATH=. .venv/bin/python experiments/push_t/e53_sigreg.py memtest|run|resume|resume80|lowlr|fs5|lowlr2|precision"""
import sys, time, json, subprocess, numpy as np, torch
sys.path.insert(0, "experiments/push_t")
from e52_data import ours_sets, probe, zs, dev, T, C
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from jepa.models.world_model import WorldModel
from jepa.data.push_t import windows, windows_fs, windows_seq, prefetch
from sklearn.neural_network import MLPRegressor
from jepa.tools.diagnostics import state_probe
from jepa.tools.device import sync, gpu_memory_gb


def extra(wm, fit_f, fit_s, test_f, test_s):
    """Pusher position R^2 (linear, same probe recipe) and dims used (participation ratio of z on the test frames)."""
    zf, zt = zs(wm, fit_f), zs(wm, test_f)
    p = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15))).fit(zf, fit_s[:, :2]).predict(zt)
    Y = test_s[:, :2]; r2 = 1 - ((p - Y) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)
    ev = np.linalg.eigvalsh(np.cov(zt.T.astype(np.float64)))
    return float(r2.mean()), float(ev.sum() ** 2 / (ev ** 2).sum())


def precision(wm, S, tag):
    """E51's probe recipe (sklearn MLP 2 x 256 early stopping, and ridge) -> median (90%) errors in u and deg."""
    tg = lambda st: np.stack([np.cos(st[:, 6]), np.sin(st[:, 6]), st[:, 4], st[:, 5], st[:, 0], st[:, 1]], 1)
    X, Xt = zs(wm, S[0]), zs(wm, S[2]); Y = tg(S[1]); sy = StandardScaler().fit(Y)
    P = {'linear': make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15))).fit(X, sy.transform(Y)),
         'mlp': make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 256), early_stopping=True, max_iter=500,
                                                             random_state=0)).fit(X, sy.transform(Y))}
    for kind in P:
        q = sy.inverse_transform(P[kind].predict(Xt)); t = tg(S[3])
        ang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(q[:, 1], q[:, 0]) - S[3][:, 6])))))
        Tp, pp = np.linalg.norm(q[:, 2:4] - t[:, 2:4], axis=1), np.linalg.norm(q[:, 4:6] - t[:, 4:6], axis=1)
        f = lambda v: f"median {np.median(v):5.1f}, 90% {np.percentile(v, 90):5.1f}"
        print(f"RES precision {tag} {kind:6s} | T pos u {f(Tp)} | angle deg {f(ang)} | pusher u {f(pp)}", flush=True)


def swap():
    """The Mac's swap use (its 8 GB memory rule); "n/a" elsewhere (2026-12-09: no sysctl swap on a cloud machine)."""
    try:
        return subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip() or "n/a"
    except OSError:
        return "n/a"


def model(lr=3e-4, fs=1, predictor="hist", optim="adam", wd=0.0):
    torch.manual_seed(0)
    return WorldModel(device=dev, D=192, head="bn", head_hidden=2048, n_dirs=1024, sigreg_kind="lewm", lam=0.09, lr=lr, fs=fs,
                      predictor=predictor, optim=optim, wd=wd)


def main():
    tr, P = ours_sets()
    if sys.argv[1] in ("memtest", "memtest_pred"):              # 50 steps at batch 64: memory and speed before the real run
        print("swap before:", swap(), flush=True)
        if sys.argv[1] == "memtest":
            wm = model(); it = windows(tr, 64, rng=np.random.default_rng(0))
        else:
            wm = model(predictor="lewm"); it = windows_seq(tr, 64, n_frames=4, fs=1, rng=np.random.default_rng(0))
        t0 = time.time()
        for s in range(50):
            f, m = (T(x) for x in next(it)); wm.step(f, m, stats=False)
        sync(dev)
        print(f"RES memtest: {(time.time() - t0) / 50:.3f} s per step at batch 64; GPU driver memory "
              f"{gpu_memory_gb(dev):.2f} GB; swap after: {swap()}", flush=True)
        return

    he = dict(np.load(C + "held_s777.npz"))
    S = (tr["frames"][:, ::5].reshape(-1, 3, 64, 64), tr["states"][:, ::5].reshape(-1, tr["states"].shape[-1]),
         he["frames"].reshape(-1, 3, 64, 64), he["states"].reshape(-1, he["states"].shape[-1]))
    mode = sys.argv[1]
    if mode == "precision":
        fs = int(sys.argv[3]) if len(sys.argv) > 3 else 1; wm = model(fs=fs)
        ck = torch.load(sys.argv[2], map_location=dev); wm.enc.load_state_dict(ck["enc"]); wm.train_mode(False)
        precision(wm, S, sys.argv[2].split("/")[-1]); return
    fs = 5 if mode == "fs5" else 1; name = {"fs5": "e53_fs5", "pred": "e53_pred", "pred2": "e53_pred2"}.get(mode, "e53_sigreg")
    resume = mode not in ("run", "fs5", "pred", "pred2"); every = 1000 if mode == "lowlr" else 2000
    if mode == "pred2":
        wm = model(5e-5, predictor="lewm", optim="adamw", wd=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(wm.opt, lambda i: i / 400 if i < 400 else 0.5 * (1 + np.cos(np.pi * (i - 400) / (40000 - 400))))
    else:
        wm = model(3e-5 if mode in ("lowlr", "lowlr2") else 3e-4, fs=fs, predictor="lewm" if mode == "pred" else "hist"); sched = None
    out, t0 = [], time.time()
    first, last, src, seed = {"run": (1, 20000, None, 0), "resume": (20001, 40000, 20000, 1), "resume80": (40001, 80000, 40000, 2),
                              "lowlr": (80001, 85000, 80000, 3), "fs5": (1, 40000, None, 0), "lowlr2": (85001, 105000, 85000, 4),
                              "pred": (1, 40000, None, 0), "pred2": (1, 40000, None, 0)}[mode]
    if resume:
        ck = torch.load(f"{C}e53_sigreg_{src}_seed0.pt", map_location=dev); wm.enc.load_state_dict(ck["enc"]); wm.pred.load_state_dict(ck["pred"])
    rng = np.random.default_rng(seed)
    it = prefetch(windows_seq(tr, 128, n_frames=4, fs=1, rng=rng) if mode in ("pred", "pred2") else
                  windows_fs(tr, 128, fs=5, rng=rng) if fs == 5 else windows(tr, 128, rng=rng))
    for s in range(first, last + 1):
        f, m = (T(x) for x in next(it)); L = wm.step(f, m, stats=(s % every == 0))
        if sched is not None:
            sched.step()
        if s == first + 199:
            sync(dev); print(f"RES speed: {(time.time() - t0) / 200:.3f} s per step; swap {swap()}", flush=True)
        if s % every == 0 or s == last:  # (2026-12-09 fix: lowlr2 ended at 105k, not a multiple of 2k: no final save)
            r2, e = probe(wm, *P); pr2, dims = extra(wm, *S)
            out.append(dict(step=s, r2=r2, err=e, pusher_r2=pr2, dims=dims, mse=L["mse"], sigreg=L["sigreg"], t=time.time() - t0))
            print(f"RES step {s}: angle R2 {r2:.3f}, median error {e:.0f} deg | pusher R2 {pr2:.2f} | dims used {dims:.1f} | "
                  f"mse {L['mse']:.5f} sigreg {L['sigreg']:.3f} | {time.time() - t0:.0f} s", flush=True)
            json.dump(out, open("out/e52/curve_sigreg" + {"run": "", "resume": "_40k", "resume80": "_80k", "lowlr": "_lowlr", "fs5": "_fs5", "lowlr2": "_lowlr2", "pred": "_pred", "pred2": "_pred2"}[mode] + ".json", "w"))
            if (mode in ("resume80", "fs5", "lowlr2", "pred", "pred2") and s % 10000 == 0) or (mode in ("lowlr", "lowlr2") and s == last):
                torch.save(dict(enc=wm.enc.state_dict(), pred=wm.pred.state_dict()), f"{C}{name}_{s}_seed0.pt")
                y = lambda st: np.column_stack([st[:, 0], st[:, 1], st[:, 4], st[:, 5], np.cos(st[:, 6]), np.sin(st[:, 6])])
                r = state_probe(zs(wm, S[0]), y(S[1]), zs(wm, S[2]), y(S[3]), names=["px", "py", "Tx", "Ty", "cos", "sin"], steps=2000)
                print(f"RES step {s} MLP probe: " + " | ".join(f"{k} {v[1]:.2f}" for k, v in r.items()), flush=True)
                if mode in ("fs5", "lowlr2", "pred", "pred2"):
                    wm.train_mode(False); precision(wm, S, f"{name} {s}")
            if mode in ("resume80", "lowlr", "fs5", "lowlr2", "pred", "pred2"):
                verdict = None
            elif resume:
                verdict = ("LENGTH ENOUGH" if r2 >= 0.6 else "PLATEAU" if r2 < 0.45 else None) if s == last else None
            else:
                verdict = "STRENGTH IMPLICATED" if r2 >= 0.5 and s <= 10000 else "STRENGTH RULED OUT" if s == 20000 and r2 < 0.2 else None
            if verdict or s == last:
                print(f"RES stop at {s}: {verdict or 'in between: report and wait'}", flush=True)
                torch.save(dict(enc=wm.enc.state_dict(), pred=wm.pred.state_dict()), f"{C}{name}_{s}_seed0.pt"); break


if __name__ == "__main__":
    main()
