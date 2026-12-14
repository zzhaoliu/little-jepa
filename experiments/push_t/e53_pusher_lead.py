"""E53 item 34 (2026-12-10, the learner: "test the pusher lead"). Lead (item 33): our MLP predictor ignores the moves because
the latent barely holds the pusher, which is what a move changes first. Cheap test, no training: across saved checkpoints
(64 px, our HistPredictor, frameskip 1), does the predictor use the moves more where the latent holds the pusher better?
Per checkpoint:
  pusher error  = median over 4,800 held-out frames (held_s777) of |pusher position read from z - true| in u, by the E51
                  probe recipe (scikit-learn MLP 2 x 256, fit on 6,600 explore_s0 frames; as e53_sigreg.precision)
  move ratio    = median latent error with the real moves / with zero moves (1,000 held-out windows, as e53_action_use);
                  1.0 = moves ignored, 0.006 = the true-state predictor (item 32)
Rule (set before running): SUPPORTED if Spearman's rank correlation between pusher error and move ratio over the trained
checkpoints is >= +0.6 AND some checkpoint with pusher error <= 15 u has ratio <= 0.8. REFUTED if a checkpoint with pusher
error <= 15 u has ratio >= 0.95. Otherwise inconclusive. Correlational: different checkpoints differ in more than the pusher.
Run: PYTHONPATH=. python experiments/push_t/e53_pusher_lead.py"""
import sys, numpy as np, torch
from scipy.stats import spearmanr
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, "experiments/push_t")
from e52_data import zs, dev, C
from jepa.models.world_model import WorldModel
from jepa.data.push_t import windows

E53 = dict(D=192, head="bn", head_hidden=2048)
CKPTS = [("untrained (E53 setting)", "e53_res_r64_0_seed0.pt", E53),
         ("bring-up 30k (D 16, our SIGReg lam 1)", "bringup_30000_seed0.pt", {}),
         ("E52 bring-up on LeWM frames 20k", "e52_lewm_data_20000_seed0.pt", {}),
         ("E53 sigreg 20k", "e53_sigreg_20000_seed0.pt", E53),
         ("E53 sigreg 40k", "e53_sigreg_40000_seed0.pt", E53),
         ("E53 sigreg 100k", "e53_sigreg_100000_seed0.pt", E53),
         ("E53 r64 20k (item 28)", "e53_res_r64_20000_seed0.pt", E53),
         ("item 33 ctrl 40k", "e53_mv_ctrl_40000_seed0.pt", E53),
         ("item 33 emb 40k", "e53_mv_emb_40000_seed0.pt", dict(E53, predictor="hist_emb"))]
tr, he = dict(np.load(C + "explore_s0.npz")), dict(np.load(C + "held_s777.npz"))
sh = tr["frames"].shape[-3:]
Ff, Sf = tr["frames"][:, ::5].reshape(-1, *sh), tr["states"][:, ::5].reshape(-1, 7)
Ft, St = he["frames"].reshape(-1, *sh), he["states"].reshape(-1, 7)
f, m = (torch.as_tensor(x, device=dev) for x in next(windows(he, 1000, rng=np.random.default_rng(1))))
del tr
rows = []
for name, ck, kw in CKPTS:
    torch.manual_seed(0); wm = WorldModel(device=dev, **kw)
    sd = torch.load(C + ck, map_location=dev, weights_only=False); wm.enc.load_state_dict(sd["enc"]); wm.pred.load_state_dict(sd["pred"])
    wm.train_mode(False)
    X, Xt = zs(wm, Ff), zs(wm, Ft)
    p = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 256), early_stopping=True, max_iter=500,
                                                     random_state=0)).fit(X, Sf[:, 0:2])
    perr = np.median(np.linalg.norm(p.predict(Xt) - St[:, 0:2], axis=1))
    with torch.no_grad():
        z = torch.cat([wm.enc(f[i:i + 100].flatten(0, 1)) for i in range(0, len(f), 100)]).view(f.shape[0], f.shape[1], -1)
        err = lambda a: ((wm.pred(z[:, 0], z[:, 1], a[:, 0], a[:, 1]) - z[:, 2]) ** 2).sum(1).median().item()
        real, zero = err(m), err(torch.zeros_like(m))
    rows.append((name, perr, real / zero))
    print(f"RES {name:40s} | pusher error {perr:5.1f} u | move ratio {real / zero:.3f} (real {real:.4f}, zero {zero:.4f})", flush=True)
t = rows[1:]
rho = spearmanr([r[1] for r in t], [r[2] for r in t]).correlation
good = [r for r in t if r[1] <= 15]
sup = rho >= 0.6 and any(r[2] <= 0.8 for r in good); ref = any(r[2] >= 0.95 for r in good)
print(f"RES Spearman rho (pusher error vs move ratio, {len(t)} trained) {rho:+.2f} | pusher <= 15 u: "
      f"{[(r[0], round(r[2], 3)) for r in good]} | verdict {'REFUTED' if ref else 'SUPPORTED' if sup else 'INCONCLUSIVE'}", flush=True)
