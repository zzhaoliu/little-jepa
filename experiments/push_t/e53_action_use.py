"""E53 item 31 readout (2026-12-10, the learner: "is our training script also very bad?"): does the predictor USE the move?
Latent prediction error (median, held_s777 windows) with the real moves, zero moves, shuffled moves, and plain copy of the
last latent. A predictor that uses the moves: real << zero and real << shuffled. Works for our HistPredictor checkpoints
(3-frame windows, frameskip 1) and the LeWM-recipe ones (4-frame windows, frameskip 5).
Run: PYTHONPATH=. python experiments/push_t/e53_action_use.py CKPT [lrec|emb] [RES]   (emb: E53 item 33, HistEmbPredictor)"""
import sys, numpy as np, torch
from jepa.models.world_model import WorldModel
from jepa.data.push_t import windows, windows_seq
from jepa.tools.device import pick
ck, lrec = sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == "lrec"; emb = len(sys.argv) > 2 and sys.argv[2] == "emb"; res = int(sys.argv[3]) if len(sys.argv) > 3 else 64
dev = pick(); torch.manual_seed(0)
name = "held_s777" + ("" if res == 64 else f"_r{res}")
d = dict(np.load(f"out/cache/pusht/{name}.npz"))
wm = WorldModel(device=dev, D=192, head="bn", head_hidden=2048, res=res, pool=4 if res != 64 else None,
                **(dict(predictor="lewm", fs=5) if lrec else dict(predictor="hist_emb") if emb else {}))
sd = torch.load(ck, map_location=dev, weights_only=False); wm.enc.load_state_dict(sd["enc"]); wm.pred.load_state_dict(sd["pred"]); wm.train_mode(False)
it = windows_seq(d, 1000, n_frames=2, fs=5, rng=np.random.default_rng(1)) if lrec else windows(d, 1000, rng=np.random.default_rng(1))
f, m = (torch.as_tensor(x, device=dev) for x in next(it))
with torch.no_grad():
    z = torch.cat([wm.enc(f[i:i + 100].flatten(0, 1)) for i in range(0, len(f), 100)]).view(f.shape[0], f.shape[1], -1)
    if lrec:   # history of 1 frame (held_s777 episodes are 11 moves: one 5-move step fits twice), predict the next latent
        err = lambda a: ((wm.pred(z[:, :1], a[:, :1])[:, -1] - z[:, 1]) ** 2).sum(1)
    else:
        err = lambda a: ((wm.pred(z[:, 0], z[:, 1], a[:, 0], a[:, 1]) - z[:, 2]) ** 2).sum(1)
    r = {k: err(a).median().item() for k, a in [("real", m), ("zero", torch.zeros_like(m)), ("shuffled", m[torch.randperm(len(m))])]}
    r["copy"] = ((z[:, -2] - z[:, -1]) ** 2).sum(1).median().item()
print(f"RES action use {ck.split('/')[-1]}: latent error median | real {r['real']:.3f} | zero {r['zero']:.3f} | shuffled "
      f"{r['shuffled']:.3f} | copy {r['copy']:.3f}", flush=True)
