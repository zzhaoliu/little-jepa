"""E31: background probe. Is the encoder's map tied to the background? (docs/experiments/, E31)

Same dot states drawn on both backgrounds (open table, Two-Room); only records whose whole push
stays clear of the wall region, so the physics is identical and only the picture differs.
Linear probe z -> (x, y, vx, vy) (least squares with a bias), fit on 4000 records, tested on 2000.
Encoders per seed: PM (point-mass round 0), N100 and F100 (E30, retrained exactly: JEPA only).
Run one seed:  PYTHONPATH=. python experiments/two_room/background_probe.py SEED  (out/e31_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/two_room/background_probe.py summary"""
import sys, json, numpy as np, torch
torch.set_num_threads(1)                                   # as E30, so the retrained encoders match it
from jepa.worlds.point_mass import PointMassWorld
from jepa.worlds.two_room import TwoRoomWorld
from jepa.data.random_walks import data_maker, batches
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from experiments.point_mass.td_critic import round0

TR = TwoRoomWorld
N_FIT, N_TEST = 4000, 2000


def records(n, seed=777):
    """-> frames on the table (n, 2, res, res), frames in Two-Room (same states), push (n, 2),
    true next state (n, 4), near-wall flag (n,). Only records clear of the wall region all the way."""
    pm, tr = PointMassWorld(seed=seed), TR(seed=0)
    keep_s, keep_p = [], []
    while sum(len(k) for k in keep_s) < n:
        s = pm.sample_states(4 * n); p = pm.sample_actions(4 * n)
        ok = ~tr.in_solid(s[:, :2]); x = s.copy()
        for _ in range(pm.ticks_per_act):
            nxt = pm.step(x, p)
            for t in np.linspace(0, 1, 11):                    # the straight path of every tick
                ok &= ~tr.in_solid(x[:, :2] + t * (nxt - x)[:, :2])
            x = nxt
        keep_s.append(s[ok]); keep_p.append(p[ok])
    s0, p = np.concatenate(keep_s)[:n], np.concatenate(keep_p)[:n]
    s1 = s0.copy()
    for _ in range(pm.ticks_per_act):
        s1 = pm.step(s1, p)
    f_pm = np.stack([pm.render(s0), pm.render(s1)], 1)
    f_tr = np.stack([tr.render(s0), tr.render(s1)], 1)
    near = np.abs(s1[:, 0] - TR.WALL_X) < 0.1                 # within 0.1 of the wall's centre line
    return f_pm, f_tr, p, s1, near


def encode(enc, frames, push):
    with torch.no_grad():
        return enc(torch.from_numpy(frames), torch.from_numpy(push)).numpy()


def fit(z, y):
    Z = np.hstack([z, np.ones((len(z), 1))])
    return np.linalg.lstsq(Z, y, rcond=None)[0]


def errors(W, z, y, near):
    pred = np.hstack([z, np.ones((len(z), 1))]) @ W
    pos = np.linalg.norm(pred[:, :2] - y[:, :2], axis=1)
    r2 = 1 - ((pred - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    return dict(pos=float(pos.mean()), pos_near=float(pos[near].mean()), pos_far=float(pos[~near].mean()),
                r2_vx=float(r2[2]), r2_vy=float(r2[3]))


def tr_encoder(seed, init_enc=None, init_pred=None):
    """E30's Two-Room JEPA training, exactly (N100 or F100)."""
    torch.manual_seed(seed)
    world = TR(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, arrive_dist=0.0)
    if init_enc is not None:
        agent.encoder.load_state_dict(init_enc.state_dict()); agent.predictor.load_state_dict(init_pred.state_dict())
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    return agent.encoder


def one_seed(seed):
    _, pm_agent, _, _ = round0(seed)
    encs = {"PM": (pm_agent.encoder, "table"), "N100": (tr_encoder(seed), "two-room"),
            "F100": (tr_encoder(seed, pm_agent.encoder, pm_agent.predictor), "two-room")}
    f_pm, f_tr, p, y, near = records(N_FIT + N_TEST)
    fr = {"table": f_pm, "two-room": f_tr}
    a, b = slice(0, N_FIT), slice(N_FIT, None)
    res = {}
    for name, (enc, home) in encs.items():
        other = "two-room" if home == "table" else "table"
        z = {k: encode(enc, v, p) for k, v in fr.items()}
        W_home, W_other = fit(z[home][a], y[a]), fit(z[other][a], y[a])
        res[name] = {"home": errors(W_home, z[home][b], y[b], near[b]),
                     "transfer": errors(W_home, z[other][b], y[b], near[b]),
                     "refit": errors(W_other, z[other][b], y[b], near[b]),
                     "z_shift": float(np.linalg.norm(z[home] - z[other], axis=1).mean()),
                     "z_spread": float(np.linalg.norm(z[home] - z[home].mean(0), axis=1).mean())}
        r = res[name]
        print(f"seed {seed} {name} (home {home}): position error home {r['home']['pos']:.3f} | "
              f"transfer {r['transfer']['pos']:.3f} | refit {r['refit']['pos']:.3f} | "
              f"z shift / spread {r['z_shift']:.2f} / {r['z_spread']:.2f}", flush=True)
    json.dump(res, open(f"out/e31_seed{seed}.json", "w"))


def summary():
    R = [json.load(open(f"out/e31_seed{s}.json")) for s in range(5)]
    g = lambda e, k, f: np.array([r[e][k][f] for r in R])
    print("E31 SUMMARY: probe position error (world units, mean over 5 seeds; reached = within 0.05)")
    print(f"{'encoder':8s}{'probe':10s}{'all':>8s}{'near wall':>11s}{'far':>8s}{'R2 vx':>8s}{'R2 vy':>8s}   per seed (all)")
    for e in ["PM", "N100", "F100"]:
        for k in ["home", "transfer", "refit"]:
            print(f"{e:8s}{k:10s}" + "".join(f"{g(e, k, f).mean():{w}.3f}" for f, w in
                  [("pos", 8), ("pos_near", 11), ("pos_far", 8), ("r2_vx", 8), ("r2_vy", 8)])
                  + "   " + " / ".join(f"{v:.3f}" for v in g(e, k, "pos")))
        zs = np.array([r[e]["z_shift"] for r in R]); sp = np.array([r[e]["z_spread"] for r in R])
        print(f"{'':8s}z moved by the background: {zs.mean():.2f} (typical z distance from the mean: {sp.mean():.2f})")
    pm_h, pm_t, pm_r = (g("PM", k, "pos").mean() for k in ["home", "transfer", "refit"])
    f_h, f_t, f_r = (g("F100", k, "pos").mean() for k in ["home", "transfer", "refit"])
    n_h = g("N100", "home", "pos").mean()
    moves = pm_t >= 0.05 and pm_h <= 0.025 and f_t >= 0.05 and f_h <= 0.025
    print(f"\nBACKGROUND MOVES THE MAP: PM home {pm_h:.3f} / transfer {pm_t:.3f}; F100 home {f_h:.3f} / transfer {f_t:.3f} "
          f"(need home <= 0.025, transfer >= 0.05, both) -> {'YES' if moves else 'NO'}")
    print(f"MAP MOVED, NOT LOST: refit PM {pm_r:.3f}, F100 {f_r:.3f} (need <= 0.025 where transfer >= 0.05) -> "
          f"{'YES' if moves and pm_r <= 0.025 and f_r <= 0.025 else 'NO' if moves else 'n/a'}")
    print(f"N100's OWN MAP IS FINE: N100 home {n_h:.3f} vs PM home {pm_h:.3f} (need within 0.01) -> "
          f"{'YES' if abs(n_h - pm_h) <= 0.01 else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
