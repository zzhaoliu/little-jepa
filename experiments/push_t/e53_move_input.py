"""E53 item 33 (2026-12-10, the learner: "run both together first"): option 1, does feeding the moves as LeWM does make our
MLP predictor use them? One change against a control trained alongside on the same GPU:
  ctrl: the E53 setting at 64 px (= item 28's r64): our CNN (width 16, BatchNorm head 2048, D 192), LeWM's SIGReg 0.09 with 1024
        directions, batch 128, Adam 3e-4, frameskip 1, seed 0; HistPredictor: cat[z_{t-1}, z_t, a_{t-1}/100, a_t/100] (388)
        -> Linear 388->256, LayerNorm, SiLU, Linear 256->256, LayerNorm, SiLU, Linear 256->192, plus z_t.
  emb:  the same, with HistEmbPredictor: each move z-scored (training data's per-dimension mean and std) then embedded,
        Linear 2->768, SiLU, Linear 768->192; MLP input cat[z_{t-1}, z_t, e(a_{t-1}), e(a_t)] (768), first layer 768->256.
40k steps; probes every 2k (as item 28); checkpoints + precision probe at 20k and 40k (e53_mv_{arm}_{step}_seed0.pt).
Readouts after: e53_action_use.py (real vs zero moves) and e53_res_planning.py full mv_{arm} (20 LeWM tasks, LeWM's planner).
Rule (set before): moves USED if real-move error < 0.8 x zero-move error; planning WORKS if full >= 40% at 40k, NOT if <= 15%.
Run: PYTHONPATH=. python experiments/push_t/e53_move_input.py emb|ctrl [--steps 40000] [--tiny]"""
import sys, os, time, json, argparse, numpy as np, torch
sys.path.insert(0, "experiments/push_t")
from e53_sigreg import extra, precision
from e52_data import probe, dev, T, C
from e53_resolution import data
from jepa.models.world_model import WorldModel
from jepa.data.push_t import windows, prefetch, MOVE_SCALE
from jepa.tools.device import sync, gpu_memory_gb


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arm", choices=["emb", "ctrl"]); ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--tiny", action="store_true"); a = ap.parse_args()
    steps = 50 if a.tiny else a.steps; every = 25 if a.tiny else 2000
    tr, he = data(64, a.tiny)
    sh = tr["frames"].shape[-3:]
    S = (tr["frames"][:, ::5].reshape(-1, *sh), tr["states"][:, ::5].reshape(-1, 7), he["frames"].reshape(-1, *sh), he["states"].reshape(-1, 7))
    P = (S[0], S[1][:, 6], S[2], S[3][:, 6])
    mv = tr["actions"].reshape(-1, 2) / MOVE_SCALE; am, asd = mv.mean(0), mv.std(0)
    torch.manual_seed(0)
    kw = dict(predictor="hist_emb", a_mean=am, a_std=asd) if a.arm == "emb" else {}
    wm = WorldModel(device=dev, D=192, head="bn", head_hidden=2048, n_dirs=1024, sigreg_kind="lewm", lam=0.09, lr=3e-4, **kw)
    print(f"RES {a.arm}: device {dev}; encoder {sum(p.numel() for p in wm.enc.parameters()) / 1e6:.2f} M, predictor "
          f"{sum(p.numel() for p in wm.pred.parameters()) / 1e3:.0f} k params; moves/100 mean {am.round(4)} std {asd.round(4)}", flush=True)
    it = prefetch(windows(tr, 128, rng=np.random.default_rng(0))); out, t0 = [], time.time()
    for s in range(1, steps + 1):
        f, m = (T(x) for x in next(it)); L = wm.step(f, m, stats=(s % every == 0))
        if s == min(200, steps):
            sync(dev); print(f"RES speed: {(time.time() - t0) / s:.3f} s per step; GPU {gpu_memory_gb(dev):.1f} GB", flush=True)
        if s % every == 0 or s == steps:
            r2, e = probe(wm, *P); pr2, dims = extra(wm, *S)
            out.append(dict(step=s, r2=r2, err=e, pusher_r2=pr2, dims=dims, mse=L["mse"], sigreg=L["sigreg"], t=time.time() - t0))
            print(f"RES step {s}: angle R2 {r2:.3f}, median error {e:.0f} deg | pusher R2 {pr2:.2f} | dims used {dims:.1f} | "
                  f"mse {L['mse']:.5f} sigreg {L['sigreg']:.3f} | {time.time() - t0:.0f} s", flush=True)
            os.makedirs("out/e53", exist_ok=True); json.dump(out, open(f"out/e53/curve_move_input_{a.arm}.json", "w"))
            if s % 20000 == 0 or s == steps:
                torch.save(dict(enc=wm.enc.state_dict(), pred=wm.pred.state_dict()), f"{C}e53_mv_{a.arm}_{s}_seed0.pt")
                wm.train_mode(False); precision(wm, S, f"{a.arm} {s}"); wm.train_mode(True)
    print(f"RES done {a.arm} at {steps} steps, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
