"""Does a SHORTER-trained encoder plan better? Same setup as run.py, stop training at T.
Run: PYTHONPATH=. python experiments/point_mass/steps_vs_score.py"""
import numpy as np, torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.data.random_walks import data_maker, batches
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent

def score(T):
    torch.manual_seed(0)
    world = PointMassWorld(seed=0)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high)
    agent.train(batches(frames, pushes, batch_size=256), steps=T, verbose=False)
    env = PointMassWorld(seed=7); f = env.reset(20)
    goal = env.sample_states(20); goal[:, 2:] = 0
    agent.reset(20); agent.receive_goal(env.render(goal))
    for _ in range(40):
        agent.observe(f); f = env.respond(agent.plan())
    s = env.true_state(); d = np.linalg.norm(s[:, :2] - goal[:, :2], axis=1)
    wall = ((s[:, :2] <= 0) | (s[:, :2] >= 1)).any(1)
    print(f"trained {T:5d} steps: reached {int((d < 0.05).sum()):2d}/20   far misses (>0.3) {int((d > 0.3).sum())}   misses at wall {int(((d >= 0.05) & wall).sum())}")

for T in [70, 200, 430, 1000, 3000]:
    score(T)
