"""E51 step 3 stage 0, POST HOC checks (after seeing the cards): is the predictor flag automatic? Recorded data only."""
import numpy as np
from lewm_cards import D, boot, cards, load, parts
S, V = load('control', 'pusht_dinowm_trainctl.h5'), load('val', 'pusht_dinowm_val.h5'); CS, CV = cards(S), cards(V)
for nm, A, C in (('seen', S, CS), ('unseen', V, CV)):
    ok, f = A['success'], ~A['success']; full = ~np.isnan(C['_eps p1'][:, 4])
    e = C['_eps p1'][:, 4]; er = np.sqrt(A['cost_rec']); Jz = np.sqrt(A['cost_plan'][:, 0])
    print(f'RES {nm} block 5, plan 1: eps on the EXECUTED plan: full-length successes {np.median(e[ok & full]):.1f} (n={int((ok & full).sum())}), failures {np.median(e[f]):.1f} (n={int(f.sum())}) | '
          f'eps on the RECORDED moves: successes {np.median(er[ok]):.1f}, failures {np.median(er[f]):.1f} | imagined distance to goal sqrt(J): {np.median(Jz[ok]):.1f}, {np.median(Jz[f]):.1f}')
    thr = np.percentile(e[ok & full], 90) if nm == 'seen' else thr
    fl = e > thr; print(f'RES {nm} flagged by eps at block 5 only (threshold {thr:.1f} from seen full-length successes): successes {100 * fl[ok & full].mean():.0f}%, failures {100 * fl[f].mean():.0f}%, interval {np.round(100 * boot(fl, A["ep"], f))}')
    c = np.nancumsum(A['contacts'] > 0, 1); tc = np.array([np.diff(c[:, [0] + [5 * k for k in range(1, 6)]], axis=1)])[0] > 0   # contact in block k
    d = np.diff(np.concatenate([np.zeros((len(ok), 1)), C['_eps p1']], 1), axis=1)
    for lab, m in (('succ', ok), ('fail', f)):
        print(f'RES {nm} {lab} growth of eps per block, with / without T contact in that block:', [f'{np.nanmedian(d[m][:, k][tc[m][:, k]]):.1f}/{np.nanmedian(d[m][:, k][~tc[m][:, k]]):.1f}' for k in range(5)], '| share of blocks with contact', np.round(tc[m].mean(0), 2))
    dt = C['_D']; print(f'RES {nm} failures: D at 0 / 25 / best in plan 1 / best in plan 2 / end: {np.median(dt[f, 0]):.1f} {np.median(dt[f, 25]):.1f} {np.median(np.nanmin(dt[f, :26], 1)):.1f} {np.median(np.nanmin(dt[f, 25:], 1)):.1f} {np.median(dt[f, 50]):.1f}'
          f' | plan 2 ended farther than it started in {100 * np.mean(dt[f, 50] > dt[f, 25]):.0f}%')
    s2 = ok & ~np.isnan(A['cost_plan'][:, 1]); print(f'RES {nm} successes with 2 plans: D at 25 median {np.median(dt[s2, 25]):.1f}')
    k = np.zeros((630,), int)                                        # failures by task: do always-failing tasks differ?
    t = A['task']; nf = np.bincount(t[f], minlength=210); always = np.isin(t, np.nonzero(nf == 3)[0])
    print(f'RES {nm} always-failing tasks ({int((nf == 3).sum())}): eps5 {np.nanmedian(e[f & always]):.1f}, J_rec < J_exec {100 * np.mean(A["cost_rec"][f & always] < A["cost_plan"][f & always, 0]):.0f}% | other failures: eps5 {np.nanmedian(e[f & ~always]):.1f}, {100 * np.mean(A["cost_rec"][f & ~always] < A["cost_plan"][f & ~always, 0]):.0f}%')
