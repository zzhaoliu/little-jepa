"""E53 item 27 (2026-12-09, the learner: "do a vit speed test on the cheap card"). Seconds per training step and peak GPU
memory for candidate encoders, all in the E53 pred setting (LeWM's predictor, 4-frame windows, LeWM's SIGReg 0.09, D 192,
batch 128 windows = 512 frames per step, Adam 3e-4). Synthetic frames (random pixels: speed does not depend on content),
so no data is built or moved.
  cnn64      our CNN at 64 px (control: 0.275 s/step on the M1, 0.042-0.046 on the RTX 2000 Ada, item 24)
  cnn224     our CNN at 224 px (the cost of testing resolution with our encoder)
  vit224     LeWM's encoder: ViT-tiny, 224 px, patch 14 (256 patches), width 192, depth 12, heads 3
  vit64_12   ViT at 64 px, patch 8 (64 patches), width 192, depth 12
  vit64_6    ViT at 64 px, patch 8, width 192, depth 6
Each in fp32 and bf16 autocast (LeWM trains in bf16). 5 warm-up steps, then --steps timed steps. A config that runs out of
memory is reported and skipped. Answers: which encoders fit, and their cost per 100k steps on this card.
Run: PYTHONPATH=. python experiments/compute/vit_speed.py [--steps 30] [--only cnn64,vit224]  -> RES lines, out/vit_speed.txt"""
import argparse, time, json, torch
from jepa.models.world_model import WorldModel
from jepa.models.encoders import FrameEncoder, FrameViT
from jepa.tools.device import pick, sync, gpu_memory_gb

CONFIGS = {"cnn64": (64, lambda: FrameEncoder(3, 192, 16, 2048, res=64, head="bn")),
           "cnn224": (224, lambda: FrameEncoder(3, 192, 16, 2048, res=224, head="bn")),
           "vit224": (224, lambda: FrameViT(res=224, patch=14, width=192, depth=12, heads=3)),
           "vit64_12": (64, lambda: FrameViT(res=64, patch=8, width=192, depth=12, heads=3)),
           "vit64_6": (64, lambda: FrameViT(res=64, patch=8, width=192, depth=6, heads=3))}


def run(name, bf16, steps, dev):
    res, make = CONFIGS[name]
    torch.manual_seed(0)
    wm = WorldModel(device=dev, D=192, head="bn", head_hidden=2048, n_dirs=1024, sigreg_kind="lewm", lam=0.09, predictor="lewm")
    wm.enc = make().to(dev)
    wm.opt = torch.optim.Adam(list(wm.enc.parameters()) + list(wm.pred.parameters()), lr=3e-4)
    f = torch.rand(128, 4, 3, res, res, device=dev); m = torch.rand(128, 3, 2, device=dev) * 2 - 1
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ctx = (lambda: torch.autocast(dev, dtype=torch.bfloat16)) if bf16 else (lambda: torch.autocast(dev, enabled=False))
    for i in range(5 + steps):
        if i == 5:
            sync(dev); t0 = time.time()
        with ctx():
            wm.step(f, m, stats=False)
    sync(dev); s = (time.time() - t0) / steps
    p = sum(x.numel() for x in wm.enc.parameters()) / 1e6
    return dict(config=name, bf16=bf16, s_per_step=s, gpu_gb=gpu_memory_gb(dev), enc_params_m=p, h_per_100k=s * 1e5 / 3600)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=30); ap.add_argument("--only", default="")
    a = ap.parse_args(); dev = pick()
    name = torch.cuda.get_device_name(0) if dev == "cuda" else dev
    print(f"device {dev} ({name}), torch {torch.__version__}", flush=True)
    for c in (a.only.split(",") if a.only else CONFIGS):
        for bf16 in (False, True):
            try:
                r = run(c, bf16, a.steps, dev)
                line = (f"RES {c:9s} {'bf16' if bf16 else 'fp32'} | {r['s_per_step']:.4f} s/step | {r['h_per_100k']:.1f} h per 100k steps"
                        f" | GPU {r['gpu_gb']:.1f} GB | encoder {r['enc_params_m']:.1f} M params")
            except torch.OutOfMemoryError:
                line = f"RES {c:9s} {'bf16' if bf16 else 'fp32'} | OUT OF MEMORY"; r = dict(config=c, bf16=bf16, oom=True)
            if dev == "cuda":
                torch.cuda.empty_cache()
            print(line, flush=True); open("out/vit_speed.txt", "a").write(json.dumps(dict(r, device=name)) + "\n")
