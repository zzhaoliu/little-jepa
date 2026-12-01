"""E50 part 3: is LeWM's Push-T success inflated by testing on training episodes? (2026-11-30)
Run with LeWM's environment: ~/Projects/le-wm/.venv/bin/python experiments/push_t/lewm_heldout_eval.py
  MODE = check (parity with eval.py seed 42 + replay of recorded moves) | run | summary
Same world, planner, normalisation and success test as ~/Projects/le-wm/eval.py (mac-local), but the task
list is FIXED (10 evenly spaced starts per episode) and the seed changes only the planner's noise.
Rule: docs/experiments/PUSH-T.md E50 part 3. Writes out/e50_heldout/ (no videos, nothing overwritten).
"""
import json, re, sys, time
from pathlib import Path
import hdf5plugin  # noqa: F401
import numpy as np
import torch
import stable_pretraining as spt
import stable_worldmodel as swm
from sklearn.preprocessing import StandardScaler
from torchvision.transforms import v2 as T

HOME, OUT, GAP, BUDGET, CHUNK = Path.home() / '.stable_worldmodel', Path('out/e50_heldout'), 25, 50, 70
COLS = ['action', 'proprio', 'state']
SETS = {'val': 'pusht_dinowm_val', 'control': 'pusht_dinowm_trainctl'}
CALLABLES = [{'method': '_set_state', 'args': {'state': {'value': 'state'}}},
             {'method': '_set_goal_state', 'args': {'goal_state': {'value': 'goal_state'}}}]
load = lambda n: swm.data.HDF5Dataset(n, keys_to_cache=COLS, cache_dir=HOME)


def setup():
    train, proc = load('pusht_expert_train'), {}
    for c in COLS:
        proc[c] = StandardScaler().fit(train.get_col_data(c))
        if c != 'action':
            proc['goal_' + c] = proc[c]
    tf = T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True),
                    T.Normalize(**spt.data.dataset_stats.ImageNet), T.Resize(size=224)])
    m = swm.wm.utils.load_pretrained('pusht/lewm').to('mps').eval().requires_grad_(False)
    m.interpolate_pos_encoding = True
    return train, proc, tf, m


def evaluate(ds, eps, starts, seed, proc, tf, model):
    world = swm.World('swm/PushT-v1', num_envs=len(eps), max_episode_steps=2 * BUDGET, image_shape=(224, 224))
    solver = swm.solver.CEMSolver(model=model, batch_size=1, num_samples=300, var_scale=1.0, n_steps=30, topk=30,
                                  device='mps', seed=seed)
    cfg = swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5)
    world.set_policy(swm.policy.WorldModelPolicy(solver=solver, config=cfg, process=proc,
                                                 transform={'pixels': tf, 'goal': tf}))
    r = world.evaluate(dataset=ds, start_steps=list(map(int, starts)), goal_offset=GAP, eval_budget=BUDGET,
                       episodes_idx=list(map(int, eps)), callables=CALLABLES, video=None)
    world.close()
    return np.asarray(r['episode_successes'], bool)


def tasks(ds):
    e, s = [], []
    for i, n in enumerate(ds.lengths):
        st = np.linspace(0, n - GAP - 1, 10).round().astype(int)
        e += [i] * 10; s += list(st)
    return np.array(e), np.array(s)


def replay(ds, eps, starts):
    w = swm.World('swm/PushT-v1', num_envs=1, max_episode_steps=100, image_shape=(224, 224)); w.reset(seed=0)
    env, hit = w.envs.envs[0].unwrapped, []
    for e, s in zip(eps, starts):
        o = ds.offsets[e] + s; st, a = ds.get_col_data('state'), ds.get_col_data('action')
        env._set_state(st[o]); env._set_goal_state(st[o + GAP])
        hit.append(any([env.step(a[o + k])[2] for k in range(GAP)]))
    return np.array(hit)


def difficulty(ds, eps, starts):
    st = ds.get_col_data('state'); o = ds.offsets[eps] + starts; a, b = st[o], st[o + GAP]
    turn = np.degrees(np.abs(np.angle(np.exp(1j * (a[:, 4] - b[:, 4])))))
    return np.linalg.norm(a[:, 2:4] - b[:, 2:4], axis=1), turn


def check():
    for n, name in SETS.items():
        ds = load(name); e, s = tasks(ds); d, t = difficulty(ds, e, s)
        print(f'RES {n}: {len(e)} tasks | recorded moves reach the goal {replay(ds, e, s).mean():.1%} | '
              f'T shift median {np.median(d):.0f} u, turn median {np.median(t):.0f} deg, T moves < 5 u in {np.mean(d < 5):.0%}', flush=True)
    train, proc, tf, m = setup()
    ep, st = train.get_col_data('episode_idx'), train.get_col_data('step_idx')
    valid = np.nonzero(st <= train.lengths[ep] - GAP - 1)[0]
    idx = np.sort(valid[np.random.default_rng(42).choice(len(valid) - 1, 50, replace=False)])
    print(f'RES replay on eval.py seed-42 tasks: {replay(train, ep[idx], st[idx]).mean():.1%}', flush=True)
    blocks = (HOME / 'pusht/pusht_results.txt').read_text().split('==== CONFIG ====')
    old = [np.array([x == 'True' for x in re.findall(r'True|False', b.split('episode_successes')[1])]) for b in blocks
           if re.search(r'^seed: 42$', b, re.M) and 'episode_successes' in b]
    r1 = evaluate(train, ep[idx], st[idx], 42, proc, tf, m); r2 = evaluate(train, ep[idx], st[idx], 42, proc, tf, m)
    print(f'RES parity seed 42: this script {r1.mean():.0%}, again {r2.mean():.0%}, same tasks agree {np.mean(r1 == r2):.0%}')
    for k, o in enumerate(old):
        print(f'RES stored run {k}: {len(o)} tasks {o.mean():.0%}, agrees with this script on {np.mean(o == r1):.0%}' if len(o) == 50 else f'RES stored run {k}: {len(o)} tasks')


def run():
    _, proc, tf, m = setup(); OUT.mkdir(parents=True, exist_ok=True)
    for seed in (0, 1, 2):
        for n, name in SETS.items():
            ds = load(name); e, s = tasks(ds)
            for c in range(0, len(e), CHUNK):
                f = OUT / f'{n}_seed{seed}_chunk{c // CHUNK}.json'
                if f.exists():
                    continue
                t0 = time.time()
                r = evaluate(ds, e[c:c + CHUNK], s[c:c + CHUNK], 1000 * seed + c // CHUNK, proc, tf, m)
                f.write_text(json.dumps(dict(ep=e[c:c + CHUNK].tolist(), start=s[c:c + CHUNK].tolist(), success=r.tolist())))
                print(f'RES {f.name}: {r.mean():.1%} ({time.time() - t0:.0f} s)', flush=True)


def summary():
    A = {}
    for n in SETS:
        A[n] = np.stack([np.concatenate([json.loads((OUT / f'{n}_seed{s}_chunk{c}.json').read_text())['success'] for c in range(3)])
                         for s in (0, 1, 2)]).reshape(3, 21, 10).astype(float)
        print('RES', n, 'per planner seed', (100 * A[n].mean((1, 2))).round(1), 'mean %.1f' % (100 * A[n].mean()),
              '| tasks with the same outcome in all 3 seeds %.0f%%' % (100 * (A[n].std(0) == 0).mean()))
    X = {n: 100 * A[n].mean(0) for n in A}                                     # (21 demos, 10 tasks), mean over seeds
    K = {}
    for n, name in SETS.items():
        ds = load(name); e, s = tasks(ds); K[n] = np.digitize(difficulty(ds, e, s)[0], [5, 40]).reshape(21, 10)
        print('RES', n, 'success by T shift <5 / 5-40 / >40 u:', [f'{X[n][K[n] == k].mean():.0f}% (n={(K[n] == k).sum()})' for k in range(3)])

    def gaps(c, v):
        raw = X['control'][c].mean() - X['val'][v].mean(); adj = 0.0
        for k in range(3):
            w = (K['val'][v] == k).mean()
            if w > 0:
                cm = K['control'][c] == k
                adj += w * (X['control'][c][cm].mean() if cm.any() else np.nan)
        return raw, adj - X['val'][v].mean()
    g, a = np.random.default_rng(0), np.arange(21)
    B = np.array([gaps(g.integers(0, 21, 21), g.integers(0, 21, 21)) for _ in range(10000)])
    for j, nm in enumerate(('raw', 'difficulty-matched')):
        lo, hi = np.nanpercentile(B[:, j], [2.5, 97.5])
        v = [x for x, ok in (('inflated', lo > 0), ('not inflated (below 10)', hi < 10)) if ok]
        print(f'RES gap control - val, {nm}: {gaps(a, a)[j]:.1f} points, 95% interval {lo:.1f} to {hi:.1f} -> {" + ".join(v) or "inconclusive"}')


if __name__ == '__main__':
    {'check': check, 'run': run, 'summary': summary}[sys.argv[1] if len(sys.argv) > 1 else 'check']()
