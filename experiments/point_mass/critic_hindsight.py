"""E13: critic on z with HINDSIGHT labels (no latent threshold), no self-stop, 3 seeds.
Goal = "there AND still". Stillness by construction: exploration walks sometimes REST
(3 zero pushes in a row); friction leaves <= 0.5 * 0.33^3 ~ 0.02 speed. Only rest moments
can be goals. The agent knows it rested from its own pushes: no threshold anywhere.
Label for (moment i, goal moment j >= i) of the same walk = j - i pushes.
No self-stop: arrive_dist = 0, the 40-push budget ends every episode (both rows).
Run: PYTHONPATH=. python experiments/point_mass/critic_hindsight.py"""
import time, numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.planning.critics import encode_goals, train_hindsight
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.evaluation.reaching import make_tasks, run_episodes, score, report

T, N_WALKS, P_REST, REST = 30, 3000, 0.15, 3
start, goal = make_tasks(200)


def explore(world):
    """Random walks with rests (moved to jepa.data.walks_with_rests). -> states (W, T+1, 4), pushes (W, T, 2)."""
    return walks_with_rests(world, N_WALKS, T, P_REST, REST)


def build(seed, verbose=True, n_pushes=2, n_records=30000, predictor=None, keep=None, world_cls=None, **world_kwargs):
    """Train JEPA + hindsight critic for one seed. -> world, agent (no self-stop), critic.
    n_pushes: pushes per training record (2 = one-step training; 3 = 2-step chain, E23).
    n_records: training records (E23a keeps total frames equal: 7500 x 12 = 30000 x 3).
    predictor: a function () -> predictor; default Predictor(16) (E24: an ensemble).
    keep: a dict; if given, filled with the JEPA data (frames, pushes) and the walks (E26).
    world_cls: default PointMassWorld (E30: TwoRoomWorld).
    world_kwargs: e.g. res=64, blob_px=2 (E16)."""
    torch.manual_seed(seed)
    world = (world_cls or PointMassWorld)(seed=seed, **world_kwargs)
    frames, pushes, _ = data_maker(world, n_records, n_pushes=n_pushes)
    agent = Agent(Encoder(world.res, 16), (predictor or (lambda: Predictor(16)))(), CEM(), world.action_low, world.action_high,
                  arrive_dist=0.0)                          # never "arrived": no self-stop
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    walks = explore(world)
    critic = train_critic(world, agent.encoder, walks, seed, verbose)
    if keep is not None:
        keep.update(frames=frames, pushes=pushes, walks=walks)
    return world, agent, critic


# moved to jepa/planning/costs.py + critics.py (2026-11-17); old names kept so every experiment still runs
encode_source = encode_goals
train_critic = train_hindsight


def experiment(seed):
    world, agent, critic = build(seed)
    base = score(run_episodes(agent, start, goal), start, goal)
    agent.planner = CEM(cost=lambda zz, gg: critic(torch.cat([zz, gg], 1)).squeeze(1))
    crit = score(run_episodes(agent, start, goal), start, goal)
    print(f"           Euclidean {base['all'][0]:.1%} -> critic {crit['all'][0]:.1%}")
    return base, crit


if __name__ == "__main__":
    results = []
    for seed in [0, 1, 2]:
        t = time.time(); results.append(experiment(seed)); print(f"  ({time.time() - t:.0f}s)")
    report("LEARNED + Euclidean latent cost, no self-stop", [r[0] for r in results])
    report("LEARNED + hindsight critic, no self-stop", [r[1] for r in results])
