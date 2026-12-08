"""E51 step 3, stage 0: report cards from the recorded runs (no new compute). Definitions and rule: PUSH-T.md E51 item 8.
Run: ~/Projects/le-wm/.venv/bin/python experiments/push_t/lewm_cards.py   -> printed, out/e51_cards.npz"""
import pickle
from pathlib import Path
import h5py, hdf5plugin  # noqa: F401
import numpy as np

F, H = Path('out/e51_footprints'), Path.home() / '.stable_worldmodel/datasets'
PB = pickle.load(open('out/e51_probes.pkl', 'rb'))


def read(z):                                                       # -> pusher xy, T xy, angle (rad)
    q = PB['sy'].inverse_transform(PB['probes']['mlp'].predict(z.reshape(-1, 192))).reshape(*z.shape[:-1], 6)
    return np.concatenate([q[..., 4:6], q[..., 2:4], np.arctan2(q[..., 1], q[..., 0])[..., None]], -1)


def parts(a, b):                                                   # pusher, T position (u), angle (deg)
    d = a[..., :5] - b[..., :5]
    return np.linalg.norm(d[..., :2], axis=-1), np.linalg.norm(d[..., 2:4], axis=-1), np.degrees(np.abs(np.angle(np.exp(1j * d[..., 4]))))


def D(a, b):
    p, t, r = parts(a, b)
    return np.maximum(np.hypot(p, t) / 20, r / 20)


def load(name, h5):
    R = [np.load(F / f'{name}_seed{s}_chunk{c}.npz') for s in range(3) for c in range(3)]
    A = {k: np.concatenate([r[k] for r in R]) for k in R[0].files}
    with h5py.File(H / h5) as f:
        st, off = f['state'][:], f['ep_offset'][:]
    A['g'] = st[off[A['ep']] + A['start'] + 25]; A['seed'] = np.repeat(np.arange(3), 210)
    A['task'] = np.tile(np.arange(210), 3); return A


def cards(A):
    n = len(A['end']); C = {}
    ms, mg = read(np.nan_to_num(A['z'])), read(A['z_goal']); Eg = D(mg, A['g'])
    for p in range(2):
        t0 = 25 * p; has = ~np.isnan(A['cost_plan'][:, p])
        E = (D(ms[:, t0], A['state'][:, t0]) + Eg) / 2; E[~has] = np.nan; C[f'encoder E p{p + 1}'] = E
        rho = np.full((n, 5), np.nan); eps = rho.copy(); last = np.full(n, -1)
        for k in range(5):
            t = t0 + 5 * (k + 1); ok = has & ~np.isnan(A['z'][:, t, 0])
            eps[ok, k] = np.linalg.norm(A['zhat'][ok, p, k + 1] - A['z'][ok, t], axis=1)
            rho[ok, k] = eps[ok, k] / np.linalg.norm(A['z'][ok, t0] - A['z'][ok, t], axis=1); last[ok] = k
        C[f'predictor rho p{p + 1}'] = np.where(last >= 0, rho[np.arange(n), last], np.nan)
        C[f'_rho p{p + 1}'], C[f'_eps p{p + 1}'] = rho, eps
        full = has & ~np.isnan(A['state'][:, t0 + 25, 0]); gap = np.full(n, np.nan)
        gap[full] = D(read(A['zhat'][full, p, 5]), A['state'][full, t0 + 25]); C[f'execution gap p{p + 1}'] = gap
        C[f'spread p{p + 1}'] = A['std'][:, p, 29].mean(-1) / A['std'][:, p, 0].mean(-1)
    C['planner regret p1'] = A['cost_plan'][:, 0] - np.minimum(A['cost_plan'][:, 0], A['cost_rec'])
    C['_D'] = D(A['state'], A['g'][:, None]); C['_Dstart'] = C['_D'][:, 0]; return C


def boot(flag, demo, sel, B=4000):
    g = np.random.default_rng(0); d = demo[sel]; f = flag[sel]; u = np.unique(d); r = []
    for _ in range(B):
        idx = np.concatenate([np.nonzero(d == x)[0] for x in g.choice(u, len(u))]); r.append(f[idx].mean())
    return np.percentile(r, [2.5, 97.5])


if __name__ == '__main__':
    S, V = load('control', 'pusht_dinowm_trainctl.h5'), load('val', 'pusht_dinowm_val.h5'); CS, CV = cards(S), cards(V)
    for nm, A in (('seen', S), ('unseen', V)):
        print('RES', nm, 'runs', len(A['end']), 'success', int(A['success'].sum()))
    med = np.median(CS['_Dstart']); print(f'RES D at the start: seen successes median {np.median(CS["_Dstart"][S["success"]]):.1f}, seen failures {np.median(CS["_Dstart"][~S["success"]]):.1f}; split at {med:.1f}')
    for key in [k for k in CS if not k.startswith('_')]:
        p2 = key.endswith('p2'); x = CS[key]; ok = ~np.isnan(x); s = S['success'] & ok; f = ~S['success'] & ok
        thr = np.percentile(x[s], 90); flag = np.where(ok, x > thr, False); ci = boot(flag, S['ep'], f)
        d = CS['_Dstart']; halves = [f'{100 * flag[f & h].mean():.0f}% of {int((f & h).sum())} (successes {100 * flag[s & h].mean():.0f}%)' for h in (d <= med, d > med)]
        xv = CV[key]; okv = ~np.isnan(xv); sv, fv = V['success'] & okv, ~V['success'] & okv; fl = xv > thr
        verdict = 'SUSPECT' if flag[f].mean() >= .3 and ci[0] > .1 else '-'
        print(f'RES {key:20s} succ median {np.median(x[s]):7.2f} (n={s.sum()}) fail median {np.median(x[f]):7.2f} (n={f.sum()}) | thr {thr:7.2f} | flagged fails {100 * flag[f].mean():3.0f}% '
              f'[{100 * ci[0]:.0f}, {100 * ci[1]:.0f}] {verdict} | easy {halves[0]} hard {halves[1]} | unseen: succ {100 * fl[sv].mean():.0f}% fail {100 * fl[fv].mean():.0f}%', flush=True)
    for p in (1, 2):
        for nm, A, C in (('seen', S, CS), ('unseen', V, CV)):
            for lab, m in (('succ', A['success']), ('fail', ~A['success'])):
                print(f'RES rho p{p} {nm} {lab} by block 1..5 (median):', np.round(np.nanmedian(C[f'_rho p{p}'][m], 0), 2), 'eps', np.round(np.nanmedian(C[f'_eps p{p}'][m], 0), 2))
    for nm, A, C in (('seen', S, CS), ('unseen', V, CV)):
        fl = ~A['success']; Dt = C['_D']; best = np.nanmin(Dt, 1); when = np.nanargmin(Dt, 1)
        print(f'RES {nm} failures: closest approach D median {np.median(best[fl]):.2f}, share <1.5 {100 * np.mean(best[fl] < 1.5):.0f}%, <2 {100 * np.mean(best[fl] < 2):.0f}%, >3 {100 * np.mean(best[fl] > 3):.0f}% | time of it <=25: {100 * np.mean(when[fl] <= 25):.0f}%, '
              f'final D median {np.nanmedian(Dt[fl, 50]):.2f}')
        for ttag, tt in (('closest approach', when), ('end', np.full(len(fl), 50))):
            ss = A['state'][np.arange(len(fl)), tt][fl]; pu, T, an = parts(ss, A['g'][fl])
            print(f'RES {nm} failures at {ttag}: pusher off median {np.median(pu):.0f} u, T off {np.median(T):.0f} u, angle {np.median(an):.0f} deg | angle fails {100 * np.mean(an >= 20):.0f}%, T alone >= 20 u {100 * np.mean(T >= 20):.0f}%, pusher alone >= 20 u {100 * np.mean(pu >= 20):.0f}%; '
                  f'only the pusher wrong (T < 20 u and angle < 20) {100 * np.mean((T < 20) & (an < 20) & (pu >= 20)):.0f}%')
        c = np.nansum(A['contacts'][fl] > 0, 1); mv = np.nan_to_num(A['state'][fl]); T50 = np.linalg.norm(A['state'][fl, 50, 2:4] - A['state'][fl, 0, 2:4], axis=1); G = np.linalg.norm(A['g'][fl, 2:4] - A['state'][fl, 0, 2:4], axis=1)
        print(f'RES {nm} failures: moves with contact median {np.median(c):.0f} of 50, never touched {100 * np.mean(c == 0):.0f}%; T moved median {np.median(T50):.0f} u, should move {np.median(G):.0f} u; T should stay (<5 u) in {100 * np.mean(G < 5):.0f}% of them')
        ok = A['success']; print(f'RES {nm} successes: moves with contact median {np.median(np.nansum(A["contacts"][ok] > 0, 1)):.0f}; J_exec p1 succ/fail median {np.median(A["cost_plan"][ok, 0]):.1f}/{np.median(A["cost_plan"][fl, 0]):.1f}, J_rec {np.median(A["cost_rec"][ok]):.1f}/{np.median(A["cost_rec"][fl]):.1f}, J_rec < J_exec in {100 * np.mean(A["cost_rec"][ok] < A["cost_plan"][ok, 0]):.0f}%/{100 * np.mean(A["cost_rec"][fl] < A["cost_plan"][fl, 0]):.0f}%')
    np.savez_compressed('out/e51_cards.npz', **{f'seen|{k}': v for k, v in CS.items()}, **{f'unseen|{k}': v for k, v in CV.items()})
