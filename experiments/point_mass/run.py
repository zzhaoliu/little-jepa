"""Story 1 (training day) + story 2 (20 episodes), point mass. Run: PYTHONPATH=. python experiments/point_mass/run.py"""
import numpy as np
import torch
from jepa.worlds.point_mass import PointMassWorld
from jepa.data.random_walks import data_maker, batches, cut_observations
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent, to_brain

torch.manual_seed(0)
N_GOALS, MAX_STEPS, REACHED = 20, 40, 0.05

# ---------- story 1: training day ----------
world = PointMassWorld(seed=0)
frames, pushes, states = data_maker(world, 30000)
agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high)
agent.train(batches(frames, pushes, batch_size=256), steps=3000)
torch.save({"encoder": agent.encoder.state_dict(), "predictor": agent.predictor.state_dict()}, "out/agent.pt")

# probe: does z know x, y, vx, vy? (fit on 4000, test on 2000 fresh records)
test_frames, test_pushes, test_states = data_maker(PointMassWorld(seed=1), 6000)
(now_f, now_p), _, _ = cut_observations(test_frames, test_pushes)
with torch.no_grad():
    z = agent.encoder(to_brain(now_f, "cpu"), to_brain(now_p, "cpu")).numpy()
Z = np.hstack([z, np.ones((len(z), 1))])
w = np.linalg.lstsq(Z[:4000], test_states[:4000, 1], rcond=None)[0]   # state at B = "now"
pred, true = Z[4000:] @ w, test_states[4000:, 1]
r2 = 1 - ((pred - true) ** 2).sum(0) / ((true - true.mean(0)) ** 2).sum(0)
print("probe R2  x %.2f  y %.2f  vx %.2f  vy %.2f" % tuple(r2))

# ---------- story 2: 20 episodes at once ----------
env = PointMassWorld(seed=7)                      # same seed as the oracle runs: same goals
frames = env.reset(N_GOALS)
goal = env.sample_states(N_GOALS); goal[:, 2:] = 0
agent.reset(N_GOALS)
agent.receive_goal(env.render(goal))
trace_state, trace_latent = [env.true_state()], []   # for plotting: true path + belief
for step in range(MAX_STEPS):                     # third-party stop: out of steps
    agent.observe(frames)
    trace_latent.append(agent.judge_distance())
    if agent.arrived().all():                     # own judgment
        break
    frames = env.respond(agent.plan())
    trace_state.append(env.true_state())
np.savez("out/episodes.npz", states=np.stack(trace_state, 1), latent=np.stack(trace_latent, 1), goal=goal)

s = env.true_state()
d = np.linalg.norm(s[:, :2] - goal[:, :2], axis=1)
at_wall = ((s[:, :2] <= 0) | (s[:, :2] >= 1)).any(1)
agent.observe(frames)
believed = agent.arrived()
print(f"reached {int((d < REACHED).sum())}/{N_GOALS} (true distance < {REACHED}) after {step + 1} steps")
print(f"misses pinned at a wall: {int(((d >= REACHED) & at_wall).sum())}")
print(f"agent BELIEVES it arrived: {int(believed.sum())}/{N_GOALS}   "
      f"(believed but wrong: {int((believed & (d >= REACHED)).sum())})")
print("true distance  :", np.round(np.sort(d), 2))
