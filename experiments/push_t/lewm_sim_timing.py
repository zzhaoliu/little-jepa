"""E51 step 2b: cost of simulating 300 candidate plans, and check that candidates can be regenerated from stored mean/std + seed."""
import time, sys
import numpy as np, torch
import stable_worldmodel as swm
from lewm_heldout_eval import GAP, SETS, load, setup
import torchvision
R = np.load('out/e51_footprints/val_seed1_chunk2.npz'); ds = load(SETS['val']); st = ds.get_col_data('state')
_, proc, tf, m = setup()
gen = torch.Generator(device='mps').manual_seed(1002)
noise = [[torch.randn(1, 300, 5, 10, generator=gen, device='mps', dtype=torch.float32).cpu().numpy()[0].reshape(300, 50) for r in range(30)] for i in range(3)]
i, o = 1, int(ds.offsets[R['ep'][1]] + R['start'][1])
def cand(i, r):                                                   # round r: noise * std_{r-1} + mean_{r-1} (round 0: std 1, mean 0)
    mean = R['mean'][i, 0, r - 1] if r else np.zeros(50, np.float32); std = R['std'][i, 0, r - 1] if r else np.ones(50, np.float32)
    c = noise[i][r] * std + mean; c[0] = mean; return c.astype(np.float32)
row = ds.load_chunk(np.array([R['ep'][i]]), np.array([R['start'][i]]), np.array([R['start'][i] + GAP + 1]))[0]
px = lambda t: tf(torchvision.tv_tensors.Image(row['pixels'][t]))[None, None]
x = lambda a: dict(pixels=px(0)[None].to('mps').expand(1, len(a), 1, 3, 224, 224), goal=px(-1)[None].to('mps').expand(1, len(a), 1, 3, 224, 224), action=torch.zeros(1, len(a), 1, 10, device='mps'))
for r in (0, 29):
    c = cand(i, r); cost = m.get_cost(x(c), torch.tensor(c.reshape(1, 300, 5, 10)).to('mps'))[0].cpu().numpy()
    print(f'RES regenerated costs, round {r}: max relative difference to the stored ones {np.abs(cost / R["costs"][i, 0, r] - 1).max():.1e}', flush=True)
w = swm.World('swm/PushT-v1', num_envs=1, max_episode_steps=100, image_shape=(224, 224)); w.reset(seed=0); env = w.envs.envs[0]
c = cand(i, 29); a = proc['action'].inverse_transform(c.reshape(-1, 2)).reshape(300, 25, 2); t0 = time.time(); px_end = []
for k in range(60):
    env.reset(seed=0); u = env.unwrapped; u._set_state(st[o]); u._set_goal_state(st[o + GAP])
    for t in range(25): u.step(a[k, t])
    px_end.append(None)
t1 = time.time(); print(f'RES simulate 60 candidates x 25 moves incl. reset: {t1 - t0:.1f} s -> {(t1 - t0) / 60 * 300:.0f} s per 300', flush=True)
t2 = time.time(); p = [np.asarray(u.render()) for _ in range(60)]; print(f'RES render 60 frames {time.time() - t2:.2f} s, shape {p[0].shape}', flush=True)
