"""E53 item 33: the 40k precision probe (E51 recipe, e53_sigreg.precision) for the move-input arms, run after training (on the
Mac: 64 px CNN + scikit-learn, ~1.5 GB) instead of inside the GPU training loop.
Run: PYTHONPATH=. python experiments/push_t/e53_mv_precision.py emb|ctrl STEP"""
import sys, numpy as np, torch
sys.path.insert(0, "experiments/push_t")
from e53_sigreg import precision
from e52_data import dev, C
from jepa.models.world_model import WorldModel
arm, step = sys.argv[1], int(sys.argv[2])
tr, he = dict(np.load(C + "explore_s0.npz")), dict(np.load(C + "held_s777.npz"))
sh = tr["frames"].shape[-3:]
S = (tr["frames"][:, ::5].reshape(-1, *sh), tr["states"][:, ::5].reshape(-1, 7), he["frames"].reshape(-1, *sh), he["states"].reshape(-1, 7))
del tr, he
wm = WorldModel(device=dev, D=192, head="bn", head_hidden=2048, n_dirs=1024, sigreg_kind="lewm", lam=0.09,
                **(dict(predictor="hist_emb") if arm == "emb" else {}))
sd = torch.load(f"{C}e53_mv_{arm}_{step}_seed0.pt", map_location=dev, weights_only=False)
wm.enc.load_state_dict(sd["enc"]); wm.pred.load_state_dict(sd["pred"]); wm.train_mode(False)
precision(wm, S, f"{arm} {step}")
