"""E52 post hoc check (after the run): is R^2 ~ 0 with an 18 deg median error just a guess at the mean? And does the
LeWM-data model read the angle on test frames with angles spread over 360 deg (our held-out set)?"""
import numpy as np, torch
from jepa.models.world_model import WorldModel
import importlib.util, sys
sys.argv = ["x", "none"]; spec = importlib.util.spec_from_file_location("e52", "experiments/push_t/e52_data.py")
E = importlib.util.module_from_spec(spec)
src = open("experiments/push_t/e52_data.py").read().split('if sys.argv[1] == "baseline":')[0]; exec(src, E.__dict__)
_, PL = E.lewm_sets(); _, PO = E.ours_sets()
for nm, P in (("LeWM val (21 demos)", PL), ("our held-out", PO)):
    a = P[3]; m = np.angle(np.mean(np.exp(1j * a))); g = np.degrees(np.abs(np.angle(np.exp(1j * (a - m)))))
    print(f"RES {nm}: always guess the mean angle -> median error {np.median(g):.0f} deg; test angles within 20 deg of 45: {100 * np.mean(np.abs(np.degrees(np.angle(np.exp(1j * (a - np.pi / 4))))) < 20):.0f}%")
wm = WorldModel(device=E.dev); wm.enc.load_state_dict(torch.load("out/cache/pusht/e52_lewm_data_20000_seed0.pt", map_location=E.dev)["enc"])
r2, e = E.probe(wm, *PO); print(f"RES LeWM-data model, probe fitted and tested on OUR frames (uniform angles): R2 {r2:.3f}, median error {e:.0f} deg")
f = np.concatenate([PL[0], PO[0]]); a = np.concatenate([PL[1], PO[1]])
r2, e = E.probe(wm, PL[0], PL[1], PL[2], PL[3]); print(f"RES same model, LeWM val again: R2 {r2:.3f}, error {e:.0f}")
