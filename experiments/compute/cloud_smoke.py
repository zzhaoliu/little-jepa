"""Cloud smoke test (docs/CLOUD-GPU.md, step 5): seconds per training step on whatever GPU this runs on.
Same model and batches as `e53_sigreg.py pred` (LeWM's SIGReg 0.09, batch 128, D 192, our CNN at 64 px, LeWM's predictor,
4-frame windows, frameskip 1), the setting measured at 0.275 s per step on the M1 (PUSH-T.md E53 item 14).
--setting hist: our HistPredictor instead (`e53_sigreg.py run`, 0.125 s per step on the M1).
Times --steps steps after 20 warm-up steps (the first steps compile kernels); no checkpoint, no probe.
Device: cuda if present, else mps, else cpu (this script only; the e5x scripts still pick mps/cpu, see docs/CLOUD-GPU.md).
Run: PYTHONPATH=. python experiments/compute/cloud_smoke.py [--steps 200] [--setting pred|hist]
     -> prints RES lines; also appended to out/cloud_smoke.txt"""
import argparse, time, json, numpy as np, torch
from jepa.models.world_model import WorldModel
from jepa.data.push_t import windows, windows_seq, prefetch

MAC = {"pred": 0.275, "hist": 0.125}                          # M1 seconds per step, same setting (PUSH-T.md E53 items 7, 14)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200); ap.add_argument("--setting", default="pred", choices=["pred", "hist"])
    ap.add_argument("--data", default="out/cache/pusht/explore_s0.npz")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    sync = torch.cuda.synchronize if dev == "cuda" else torch.mps.synchronize if dev == "mps" else (lambda: None)
    name = torch.cuda.get_device_name(0) if dev == "cuda" else dev
    print(f"device {dev} ({name}), torch {torch.__version__}", flush=True)

    tr = dict(np.load(a.data))
    torch.manual_seed(0)
    wm = WorldModel(device=dev, D=192, head="bn", head_hidden=2048, n_dirs=1024, sigreg_kind="lewm", lam=0.09, lr=3e-4,
                    fs=1, predictor="lewm" if a.setting == "pred" else "hist")
    rng = np.random.default_rng(0)
    it = prefetch(windows_seq(tr, 128, n_frames=4, fs=1, rng=rng) if a.setting == "pred" else windows(tr, 128, rng=rng))
    T = lambda x: torch.from_numpy(np.asarray(x, np.float32)).to(dev)

    for _ in range(20):                                       # warm-up, not timed
        f, m = (T(x) for x in next(it)); wm.step(f, m, stats=False)
    sync(); t0 = time.time()
    for _ in range(a.steps):
        f, m = (T(x) for x in next(it)); wm.step(f, m, stats=False)
    sync(); s = (time.time() - t0) / a.steps
    L = wm.step(*(T(x) for x in next(it)))                    # one step with numbers read back: is the loss finite?
    mem = torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else float("nan")
    res = dict(device=name, setting=a.setting, steps=a.steps, s_per_step=round(s, 4), mac_s_per_step=MAC[a.setting],
               speedup=round(MAC[a.setting] / s, 1), peak_gpu_gb=round(mem, 2), mse=L["mse"], sigreg=L["sigreg"])
    print(f"RES {a.setting} on {name}: {s:.4f} s per step (M1: {MAC[a.setting]}) -> {MAC[a.setting] / s:.1f}x faster; "
          f"peak GPU memory {mem:.2f} GB; mse {L['mse']:.5f} sigreg {L['sigreg']:.3f}", flush=True)
    with open("out/cloud_smoke.txt", "a") as fh:
        fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
