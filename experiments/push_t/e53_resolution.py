"""E53 item 28 (2026-12-09, the learner: "run the resolution test"). Is 64 px a culprit? One change: frame size.
Both arms: the E53 setting (our CNN, width 16; LeWM's SIGReg 0.09 at batch 128; D 192; BatchNorm head 2048; our HistPredictor,
history 2; frameskip 1; Adam 3e-4; seed 0), 40k steps, the same exploration data (explore_s0, seed 0) rendered at the arm's
size: the physics and the moves are identical (rendering draws no random numbers), only the pixels differ.
  r64:  64 x 64 px (1 px = 8 u)         r224: 224 x 224 px (1 px = 2.3 u, LeWM's size)
At 224 the CNN's map is 14 x 14 cells; it is averaged to 4 x 4 (FrameEncoder pool=4), so the head is exactly the 64 px one.
Probes: linear angle R2 every 2k (as e53_sigreg); at 20k and 40k the precision probe (E51 recipe) and a checkpoint.
Planning (not here): `e53_ours_in_lewm_solver.py` arms r64 / r224 (LeWM's planner + cost) and encoder-only (simulator futures +
our latent cost in LeWM's planner), on the Mac.
Rule (set before): resolution IS a culprit if r224 beats r64 by >= 25 points in either planning arm, or halves the precision
probe's T median; NOT shown if within 10 points and T within 20%. A null result does not clear resolution (another
bottleneck can mask it); the encoder-only arm removes the predictor from that mask.
Data: built on the machine that uses it (r224: ~4.6 GB in memory for explore_s0, cached as explore_s0_r224.npz).
Run: PYTHONPATH=. python experiments/push_t/e53_resolution.py r64|r224 [--steps 40000] [--tiny]   (--tiny: 20 episodes, 50 steps)"""
import sys, os, time, json, argparse, numpy as np, torch
sys.path.insert(0, "experiments/push_t")
from e53_sigreg import extra, precision
from e52_data import probe, dev, T, C
from jepa.models.world_model import WorldModel
from jepa.worlds.push_t import PushTWorld
from jepa.data.push_t import explore, windows, prefetch
from jepa.tools.device import sync, gpu_memory_gb


def data(res, tiny):
    out = {}
    for name, n, length, seed in (("explore_s0", 600, 50, 0), ("held_s777", 400, 11, 777)):
        if tiny:
            n = 20
        path = f"{C}{name}{'' if res == 64 else f'_r{res}'}{'_tiny' if tiny else ''}.npz"
        if os.path.exists(path):
            out[name] = dict(np.load(path))
        else:
            t = time.time(); out[name] = explore(PushTWorld(seed=seed, res=res), n, length=length, seed=seed); np.savez(path, **out[name])
            print(f"RES data {name} at {res} px built in {time.time() - t:.0f} s: frames {out[name]['frames'].shape}", flush=True)
    return out["explore_s0"], out["held_s777"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("arm", choices=["r64", "r224"]); ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--tiny", action="store_true"); a = ap.parse_args()
    res = int(a.arm[1:]); steps = 50 if a.tiny else a.steps; every = 25 if a.tiny else 2000
    tr, he = data(res, a.tiny)
    sh = tr["frames"].shape[-3:]
    S = (tr["frames"][:, ::5].reshape(-1, *sh), tr["states"][:, ::5].reshape(-1, 7), he["frames"].reshape(-1, *sh), he["states"].reshape(-1, 7))
    P = (S[0], S[1][:, 6], S[2], S[3][:, 6])
    torch.manual_seed(0)
    wm = WorldModel(device=dev, D=192, head="bn", head_hidden=2048, n_dirs=1024, sigreg_kind="lewm", lam=0.09, lr=3e-4,
                    res=res, pool=4 if res != 64 else None)
    print(f"RES {a.arm}: device {dev}; encoder {sum(p.numel() for p in wm.enc.parameters()) / 1e6:.2f} M params", flush=True)
    it = prefetch(windows(tr, 128, rng=np.random.default_rng(0))); out, t0 = [], time.time()
    for s in range(1, steps + 1):
        f, m = (T(x) for x in next(it)); L = wm.step(f, m, stats=(s % every == 0))
        if s == min(200, steps):
            sync(dev); print(f"RES speed: {(time.time() - t0) / s:.3f} s per step; GPU {gpu_memory_gb(dev):.1f} GB", flush=True)
        if s % every == 0:
            r2, e = probe(wm, *P); pr2, dims = extra(wm, *S)
            out.append(dict(step=s, r2=r2, err=e, pusher_r2=pr2, dims=dims, mse=L["mse"], sigreg=L["sigreg"], t=time.time() - t0))
            print(f"RES step {s}: angle R2 {r2:.3f}, median error {e:.0f} deg | pusher R2 {pr2:.2f} | dims used {dims:.1f} | "
                  f"mse {L['mse']:.5f} sigreg {L['sigreg']:.3f} | {time.time() - t0:.0f} s", flush=True)
            os.makedirs("out/e53", exist_ok=True); json.dump(out, open(f"out/e53/curve_resolution_{a.arm}.json", "w"))
            if s % 20000 == 0 or s == steps:
                torch.save(dict(enc=wm.enc.state_dict(), pred=wm.pred.state_dict()), f"{C}e53_res_{a.arm}_{s}_seed0.pt")
                wm.train_mode(False); precision(wm, S, f"{a.arm} {s}")
    print(f"RES done {a.arm} at {steps} steps, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
