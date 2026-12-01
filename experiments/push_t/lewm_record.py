"""E51 footprints: rerun E50 part 3's 1,260 runs of LeWM on Push-T and RECORD what each module produced.
Run with LeWM's environment: ~/Projects/le-wm/.venv/bin/python experiments/push_t/lewm_record.py [test]
Nothing about the runs changes (same chunks, same planner seeds, no extra random numbers are drawn), so the
outcomes must equal the stored ones; every chunk checks that and says so. No videos. Resumable.
Writes out/e51_footprints/{val,control}_seed{0,1,2}_chunk{0,1,2}.npz, per run (first axis), times t in moves:
  state     (51, 7)     true [pusher x, y, T x, y, T angle, pusher vx, vy] after t moves (nan after the end)
  contacts  (51,)       contact points with the T reported by the simulator, per move
  z         (51, 192)   Enc of the frame shown to the agent at t (t = 0: the stored dataset frame)
  action    (50, 2)     executed move (world units / 100)
  z_goal    (192,)      Enc of the stored goal frame
  end       ()          moves until the run stopped (success, or 50)
  success, ep, start
and per plan p = 0, 1 (p = 1 is nan if the run ended in plan 0):
  zhat      (2, 6, 192) model's imagination of the returned mean: zhat[0] = Enc(start), zhat[k] = block k
  cost_plan (2,)        cost of the returned mean (CEM itself never scores it)
  mean, std (2, 30, 50) CEM's action distribution after each round (normalised actions, 5 blocks x 10)
  costs     (2, 30, 300) the cost of every sample of every round
  zhat_rec, cost_rec    the same imagination for the RECORDED moves (plan 0 only): (6, 192), ()
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import stable_worldmodel as swm
from lewm_heldout_eval import BUDGET, CALLABLES, CHUNK, GAP, SETS, load, setup, tasks

SRC, OUT = Path('out/e50_heldout'), Path('out/e51_footprints')


class CostLog:
    """CEM callback: costs, mean and std of every round (one env per batch)."""
    output_key = 'log'
    def __init__(self): self.history = []
    def reset(self): self.history = []
    def start_batch(self): self.history.append([])
    def __call__(self, costs, mean, var, **_):
        self.history[-1].append((costs[0].cpu().numpy(), mean[0].flatten().cpu().numpy(), var[0].flatten().cpu().numpy()))
    def end_solve(self): pass


class Recorder(swm.policy.WorldModelPolicy):
    def get_action(self, info, **kw):
        info_t = self._prepare_info(info)
        dead = np.asarray(info_t['terminated']).reshape(-1).astype(bool) if 'terminated' in info_t else np.zeros(self.env.num_envs, bool)
        idx = [i for i in range(self.env.num_envs) if len(self._action_buffer[i]) == 0 and not dead[i]]
        if self.t == 0:
            self.on_first(info, info_t)
        out = super().get_action(info, **kw)
        if idx:
            p = self.t // 25; h = self.solver.callbacks[0].history
            assert len(h) == len(idx) and len(h[0]) == 30
            for j, i in enumerate(idx):
                self.rec['costs'][i, p] = np.stack([r[0] for r in h[j]])
                self.rec['mean'][i, p] = np.stack([r[1] for r in h[j]]); self.rec['std'][i, p] = np.stack([r[2] for r in h[j]])
                a = torch.tensor(self.rec['mean'][i, p, -1].reshape(1, 1, 5, 10), dtype=torch.float32)
                self.rec['zhat'][i, p], self.rec['cost_plan'][i, p] = self.imagine(info_t, i, a)
                if p == 0:
                    self.rec['zhat_rec'][i], self.rec['cost_rec'][i] = self.imagine(info_t, i, self.recorded[i:i + 1][None])
        self.rec['action'][np.arange(len(dead))[~dead], self.t] = out.reshape(len(dead), 2)[~dead]
        return out

    @torch.inference_mode()
    def imagine(self, info_t, i, a):
        x = {k: info_t[k][i:i + 1].to('mps', torch.float32)[:, None] for k in ('pixels', 'goal')}
        x['action'] = torch.zeros(1, 1, 1, 10, device='mps')
        cost = self.solver.model.get_cost(x, a.to('mps'))
        return x['predicted_emb'][0, 0].cpu().numpy(), float(cost[0, 0])


@torch.inference_mode()
def encode(model, px):                                             # px: transformed (n, 3, 224, 224)
    return np.concatenate([model.encode({'pixels': b[:, None].to('mps', torch.float32)})['emb'][:, 0].cpu().numpy()
                           for b in px.split(32)])


def record(ds, eps, starts, seed, proc, tf, model):
    n = len(eps)
    world = swm.World('swm/PushT-v1', num_envs=n, max_episode_steps=2 * BUDGET, image_shape=(224, 224))
    solver = swm.solver.CEMSolver(model=model, batch_size=1, num_samples=300, var_scale=1.0, n_steps=30, topk=30,
                                  device='mps', seed=seed, callbacks=[CostLog()])
    pol = Recorder(solver=solver, config=swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5), process=proc,
                   transform={'pixels': tf, 'goal': tf})
    nan = lambda *s: np.full((n, *s), np.nan, np.float32)
    pol.t, R = 0, dict(state=nan(51, 7), contacts=nan(51), z=nan(51, 192), action=nan(50, 2), z_goal=nan(192),
                       zhat=nan(2, 6, 192), cost_plan=nan(2), mean=nan(2, 30, 50), std=nan(2, 30, 50), costs=nan(2, 30, 300),
                       zhat_rec=nan(6, 192), cost_rec=nan())
    pol.rec = R; o = ds.offsets[eps] + starts
    act = proc['action'].transform(ds.get_col_data('action')[o[:, None] + np.arange(GAP)].reshape(-1, 2))
    pol.recorded = torch.tensor(act.reshape(n, 5, 10), dtype=torch.float32)

    def first(info, info_t):
        R['state'][:, 0] = info['state'][:, 0]; R['z'][:, 0] = encode(model, info_t['pixels'][:, 0])
        R['z_goal'][:] = encode(model, info_t['goal'][:, 0])
    pol.on_first = first
    end, step = np.full(n, BUDGET), world.envs.step

    def spy(actions, mask=None):
        out = step(actions, mask=mask); live = np.ones(n, bool) if mask is None else np.asarray(mask)
        pol.t += 1; info = out[-1]; w = np.nonzero(live)[0]
        R['state'][w, pol.t] = info['state'][w, 0]; R['contacts'][w, pol.t] = info['n_contacts'][w, 0]
        px = torch.stack([tf(x) for x in info['pixels'][w, 0].transpose(0, 3, 1, 2).copy()
                          for x in [__import__('torchvision').tv_tensors.Image(torch.from_numpy(x))]])
        R['z'][w, pol.t] = encode(model, px)
        end[w[np.asarray(out[2])[w]]] = pol.t
        return out
    world.envs.step = spy
    world.set_policy(pol)
    r = world.evaluate(dataset=ds, start_steps=list(map(int, starts)), goal_offset=GAP, eval_budget=BUDGET,
                       episodes_idx=list(map(int, eps)), callables=CALLABLES, video=None)
    world.close()
    R.update(end=end, success=np.asarray(r['episode_successes'], bool), ep=eps, start=starts)
    return R


def main():
    _, proc, tf, m = setup(); OUT.mkdir(parents=True, exist_ok=True)
    quick = sys.argv[1:] == ['test']
    for seed in (0, 1, 2):
        for name, fname in SETS.items():
            ds = load(fname); e, s = tasks(ds)
            for c in range(3):
                f = OUT / f'{name}_seed{seed}_chunk{c}.npz'
                if f.exists():
                    continue
                t0, sl = time.time(), slice(c * CHUNK, (c + 1) * CHUNK)
                if quick:                                          # 2 runs, not saved: shapes and file size only
                    sl = slice(0, 2)
                R = record(ds, e[sl], s[sl], 1000 * seed + c, proc, tf, m)
                old = np.array(json.loads((SRC / f'{name}_seed{seed}_chunk{c}.json').read_text())['success'])
                if quick:
                    print('RES', {k: np.asarray(v).shape for k, v in R.items()}, 'bytes', sum(np.asarray(v).nbytes for v in R.values()))
                    print('RES end', R['end'], 'success', R['success'], 'cost_plan', R['cost_plan'], 'last round min', R['costs'][:, :, -1].min(-1),
                          'cost_rec', R['cost_rec'], '| zhat[0] vs z(start) max diff', np.abs(R['zhat'][:, 0, 0] - R['z'][:, 0]).max(),
                          '| plan check: cost from z arrays', ((R['zhat'][:, 0, 5] - R['z_goal']) ** 2).sum(-1)); return
                np.savez_compressed(OUT / 'partial.npz', **R); (OUT / 'partial.npz').rename(f)
                print(f'RES {f.name}: {R["success"].mean():.1%} ({time.time() - t0:.0f} s), same outcomes as the stored run: '
                      f'{np.mean(R["success"] == old):.1%}', flush=True)


if __name__ == '__main__':
    main()
