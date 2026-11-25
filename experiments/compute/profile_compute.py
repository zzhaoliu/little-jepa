"""Where does the time go? Times each part of a typical experiment on CPU (1 thread, 4 threads)
and on the M1 GPU (MPS). Run ALONE (nothing else using the cores), after E45.
Parts:
  1. world-model training step (encoder + predictor + SIGReg, batch 256)   [E45: 48k steps x 6]
  2. critic TD training step (batch 1024, 8 candidates)                    [20k steps x 6]
  3. one planning call for 200 dots (CEM 300 x 10 x 5, predictor + critic)  [40 per episode set]
  4. world engine: Two-Room physics, one push (5 ticks) for 60k states, and rendering 200 frames
Then the estimated share of one E45 seed's time per part (from the counts in brackets).
Run: PYTHONPATH=. python experiments/compute/profile_compute.py   -> out/profile_compute.txt"""
import time, numpy as np, torch
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.planning.critics import critic_net, train_td
from experiments.two_room.two_room_r0 import TR, tr_start, tr_goal


def timed(fn, reps, sync=None):
    fn()                                                       # warm-up (MPS compiles kernels)
    if sync: sync()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    if sync: sync()
    return (time.perf_counter() - t) / reps


def wm_step_time(device, threads, frames, pushes):
    torch.set_num_threads(threads)
    w = TR(seed=0)
    a = Agent(Encoder(w.res, 16), Predictor(16), CEM(), w.action_low, w.action_high, device=device)
    it = batches(frames, pushes, batch_size=256)
    sync = torch.mps.synchronize if device == "mps" else None
    return timed(lambda: a.train(it, 1, verbose=False), 100, sync)


def critic_step_time(threads, world, agent, walks):
    torch.set_num_threads(threads)
    t = time.perf_counter(); train_td(world, agent.encoder, agent.predictor, walks, 0, verbose=False, steps=200)
    return (time.perf_counter() - t) / 200                     # includes encoding the walks once (small)


def plan_time(device, threads, agent, critic):
    torch.set_num_threads(threads)
    enc, pred, cr = agent.encoder.to(device), agent.predictor.to(device), critic.to(device)
    C = lambda z, g: cr(torch.cat([z, g], 1)).squeeze(1)
    planner = CEM(cost=C)
    z = torch.randn(200, 16, device=device); g = torch.randn(200, 16, device=device)
    lo, hi = torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 1.0])
    sync = torch.mps.synchronize if device == "mps" else None
    with torch.no_grad():
        r = timed(lambda: planner(z, g, pred, lo, hi), 5, sync)
    enc.to("cpu"); pred.to("cpu"); cr.to("cpu")
    return r


if __name__ == "__main__":
    lines = []
    say = lambda s: (print(s, flush=True), lines.append(s))
    w = TR(seed=0)
    frames, pushes, _ = data_maker(w, 30000)
    agent = Agent(Encoder(w.res, 16), Predictor(16), CEM(), w.action_low, w.action_high)
    walks = walks_with_rests(TR(seed=0), 3000)
    critic = critic_net()
    devs = [("cpu", 1), ("cpu", 4)] + ([("mps", 1)] if torch.backends.mps.is_available() else [])
    say("1. world-model training step (ms)")
    wm = {f"{d}x{n}": 1000 * wm_step_time(d, n, frames, pushes) for d, n in devs}
    for k, v in wm.items(): say(f"   {k:7s} {v:7.1f}")
    say("2. critic TD training step, cpu (ms)")
    cs = {f"cpux{n}": 1000 * critic_step_time(n, w, agent, walks) for n in [1, 4]}
    for k, v in cs.items(): say(f"   {k:7s} {v:7.1f}")
    say("3. one planning call, 200 dots (ms)")
    pl = {f"{d}x{n}": 1000 * plan_time(d, n, agent, critic) for d, n in devs}
    for k, v in pl.items(): say(f"   {k:7s} {v:7.1f}")
    torch.set_num_threads(1)
    s = np.repeat(tr_start, 300, 0).astype(np.float32); a = np.random.default_rng(0).uniform(-1, 1, (len(s), 2)).astype(np.float32)
    def push():
        st = s
        for _ in range(5):
            st = w.step(st, a)
    ph = 1000 * timed(push, 5)
    rd = 1000 * timed(lambda: w.render(tr_start), 20)
    say(f"4. world engine, numpy: one push for 60k states {ph:.1f} ms; render 200 frames {rd:.1f} ms")
    say("   (the planner with LEARNED imagination never calls the engine; true-physics swaps call it 10 x 5 x per planning call)")
    # one E45 seed: 6 retrainings (48k WM steps + 20k critic steps) + 7 test replays + 6 play runs (40 planning calls each)
    n_wm, n_cr, n_pl = 6 * 48000, 6 * 20000, 13 * 40
    for k in ["cpux1", "cpux4"] + (["mpsx1"] if "mpsx1" in wm else []):
        tw = n_wm * wm[k] / 1000; tc = n_cr * cs.get(k, cs["cpux1"]) / 1000; tp = n_pl * pl[k] / 1000
        tot = tw + tc + tp
        say(f"E45 seed estimate on {k}: world model {tw / 60:5.0f} min ({tw / tot:.0%}), critic {tc / 60:4.0f} min ({tc / tot:.0%}), "
            f"planning {tp / 60:4.0f} min ({tp / tot:.0%}); total {tot / 60:.0f} min")
    open("out/profile_compute.txt", "w").write("\n".join(lines) + "\n")
