"""E53 item 31 (2026-12-10, the learner: "go for A, run both"). Our CNN encoder + LeWM's predictor with LeWM's full recipe.
Arms (one change between them, frame size):  A = lr64 (64 px)   B = lr224 (224 px, conv map averaged 14 -> 4, MatrixPool)
Kept from E53: our CNN (width 16), BatchNorm head 2048, D 192, LeWM's SIGReg 0.09 (1024 directions), batch 128, our
exploration data (explore_s0, 600 episodes; frames redrawn at 224 for B), seed 0.
LeWM's settings copied (le-wm config/train/lewm.yaml, model/lewm.yaml, data/pusht.yaml; jepa/models/lewm_predictor.py
matches them): predictor ARPredictor (AdaLN-zero, depth 6, 16 heads of 64, MLP 2048, dropout 0.1), history 3, 1 prediction
step (windows of 4 frames), frameskip 5 (one predictor step = 5 moves, its action = the 5 moves, 10 numbers); AdamW 5e-5,
weight decay 1e-3, linear warm-up from 0 over the first 1% of steps then cosine to 0 at the last step; bf16 autocast.
Differences left: our CNN at 64/224 px instead of ViT-tiny at 224; our exploration data instead of expert demonstrations;
100k steps (LeWM: 100 epochs of its far larger data).
Readouts: every 2k a linear probe per variable on held_s777 (R2 and median error: pusher x/y, T x/y in u, angle in deg);
checkpoints (+ optimiser state) at 25k, 50k, 100k; after training the precision probe (E51 recipe). Planning is run by
the chain (e53_res_planning.py full / enc_only on these checkpoints).
Rule (set before): full planning arm (LeWM's planner, 20 LeWM tasks) >= 40% at 100k -> LeWM's predictor recipe works with
our encoder (adopt it); <= 15% -> it does not (next: data, or the latent's predictability); between: partly.
Run: PYTHONPATH=. python experiments/push_t/e53_lewm_recipe.py lr64|lr224 [--steps 100000] [--tiny]"""
import sys, os, time, json, argparse, numpy as np, torch
sys.path.insert(0, "experiments/push_t")
from e53_sigreg import precision
from e52_data import dev, T, C, zs
from e53_resolution import data
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from jepa.models.world_model import WorldModel
from jepa.data.push_t import windows_seq, prefetch
from jepa.tools.device import sync, gpu_memory_gb


def lin_probe(wm, S):
    """Linear probe per variable: fit on S[0], S[1] (training frames, states), test on S[2], S[3]. -> one text line."""
    tg = lambda st: np.stack([st[:, 0], st[:, 1], st[:, 4], st[:, 5], np.cos(st[:, 6]), np.sin(st[:, 6])], 1)
    X, Xt = zs(wm, S[0]), zs(wm, S[2]); Y, Yt = tg(S[1]), tg(S[3])
    q = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15))).fit(X, Y).predict(Xt)
    r2 = 1 - ((q - Yt) ** 2).sum(0) / ((Yt - Yt.mean(0)) ** 2).sum(0)
    pe = np.linalg.norm(q[:, 0:2] - Yt[:, 0:2], axis=1); te = np.linalg.norm(q[:, 2:4] - Yt[:, 2:4], axis=1)
    ae = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(q[:, 5], q[:, 4]) - S[3][:, 6])))))
    return (f"pusher x/y R2 {r2[0]:.2f}/{r2[1]:.2f} err {np.median(pe):.1f} u | T x/y R2 {r2[2]:.2f}/{r2[3]:.2f} err "
            f"{np.median(te):.1f} u | angle R2 {(r2[4] + r2[5]) / 2:.2f} err {np.median(ae):.1f} deg")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arm", choices=["lr64", "lr224"]); ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--tiny", action="store_true"); a = ap.parse_args()
    res = int(a.arm[2:]); steps = 60 if a.tiny else a.steps; every = 20 if a.tiny else 2000
    saves = {steps} if a.tiny else {25000, 50000, steps}
    tr, he = data(res, a.tiny)
    sh = tr["frames"].shape[-3:]
    S = (tr["frames"][:, ::5].reshape(-1, *sh), tr["states"][:, ::5].reshape(-1, 7), he["frames"].reshape(-1, *sh), he["states"].reshape(-1, 7))
    torch.manual_seed(0)
    wm = WorldModel(device=dev, D=192, head="bn", head_hidden=2048, n_dirs=1024, sigreg_kind="lewm", lam=0.09, lr=5e-5,
                    optim="adamw", wd=1e-3, fs=5, predictor="lewm", res=res, pool=4 if res != 64 else None)
    warm = max(1, int(0.01 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(wm.opt, lambda i: i / warm if i < warm else 0.5 * (1 + np.cos(np.pi * (i - warm) / (steps - warm))))
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if dev == "cuda" else (lambda: torch.autocast("cpu", enabled=False))
    print(f"RES {a.arm}: device {dev}; encoder {sum(p.numel() for p in wm.enc.parameters()) / 1e6:.2f} M, predictor "
          f"{sum(p.numel() for p in wm.pred.parameters()) / 1e6:.2f} M params; {steps} steps, warm-up {warm}", flush=True)
    it = prefetch(windows_seq(tr, 128, n_frames=4, fs=5, rng=np.random.default_rng(0))); t0 = time.time(); out = []
    for s in range(1, steps + 1):
        f, m = (T(x) for x in next(it))
        with amp():
            L = wm.step(f, m, stats=(s % every == 0))
        sched.step()
        if s == min(200, steps):
            sync(dev); print(f"RES speed: {(time.time() - t0) / s:.3f} s per step; GPU {gpu_memory_gb(dev):.1f} GB", flush=True)
        if s % every == 0:
            line = lin_probe(wm, S); wm.train_mode(True)
            out.append(dict(step=s, probe=line, mse=L["mse"], sigreg=L["sigreg"], t=time.time() - t0))
            print(f"RES step {s}: {line} | mse {L['mse']:.5f} sigreg {L['sigreg']:.3f} | lr {sched.get_last_lr()[0]:.1e} | "
                  f"{time.time() - t0:.0f} s", flush=True)
            os.makedirs("out/e53", exist_ok=True); json.dump(out, open(f"out/e53/curve_lrecipe_{a.arm}.json", "w"))
        if s in saves:
            torch.save(dict(enc=wm.enc.state_dict(), pred=wm.pred.state_dict(), opt=wm.opt.state_dict(), sched=sched.state_dict(),
                            step=s), f"{C}e53_lrec_{a.arm}_{s}_seed0.pt")
            print(f"RES saved step {s}", flush=True)
    wm.train_mode(False); precision(wm, S, f"{a.arm} {steps}")
    print(f"RES done {a.arm} at {steps} steps, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
