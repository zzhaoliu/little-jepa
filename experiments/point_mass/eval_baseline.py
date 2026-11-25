"""E10: the honest baseline. 200 fixed tasks; learned agent x 3 training seeds; oracle (true
state + true physics, same CEM, full Euclidean cost). Run: PYTHONPATH=. python experiments/point_mass/eval_baseline.py"""
import time, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.data.random_walks import data_maker, batches
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.evaluation.reaching import make_tasks, run_episodes, score, report, OracleAgent

start, goal = make_tasks(200)
t = time.time()
torch.manual_seed(0)
report("ORACLE: true state + true physics, Euclidean cost", [score(run_episodes(OracleAgent(CEM()), start, goal), start, goal)])
print(f"  ({time.time() - t:.0f}s)")

learned = []
for seed in [0, 1, 2]:
    t = time.time(); torch.manual_seed(seed)
    world = PointMassWorld(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high)
    agent.train(batches(frames, pushes, batch_size=256), steps=3000, verbose=False)
    learned.append(score(run_episodes(agent, start, goal), start, goal))
    print(f"  seed {seed} done: {learned[-1]['all'][0] * 100:.1f}% ({time.time() - t:.0f}s)")
report("LEARNED agent: pixels only, Euclidean latent cost", learned)
