"""E43: swap test on ALL failures of the 48k agent (E42 S48). Which part causes what is left?

Agent: E42 S48, rebuilt exactly (JEPA 48k steps, lr 1e-3, TD rest-recipe critic). Two-Room, 5 seeds.
Weights cached to out/cache/e43/. BASE must reproduce E42 S48's outcome rates in every seed.
TARGET tasks per seed: every task that did not end as SUCCESS (all failure kinds).
CONTROL tasks per seed: 15 random successes (do the swaps break successes?).
Variants (as E40; only the named part changes):
  BASE      learned imagination, CEM 300 samples, seed 0
  RESEED    as BASE, CEM seed 1 (chance flips)
  BIG       learned imagination, CEM 1200 samples, 120 elites (search precision)
  TRUE      true physics imagines (re-rendered, re-encoded by the same encoder, same critic)
  TRUE+BIG  true physics, 600 samples, 60 elites
Rules (docs/experiments/, E43, set before running), pooled over 5 seeds, on TARGET tasks:
  fix rate = share ending as SUCCESS; chance = RESEED's fix rate
  PREDICTOR IS A CAUSE      TRUE fixes >= 50% AND >= chance + 25 points
  SEARCH IS A CAUSE         BIG fixes  >= 50% AND >= chance + 25 points
  CRITIC IS THE MAIN CAUSE  TRUE+BIG fixes < 50%
Also (no rule): the same table split by the BASE failure kind.
Run one seed:  PYTHONPATH=. python experiments/two_room/swap_failures_48k.py SEED   (out/e43_seedSEED.json)
Summary:       PYTHONPATH=. python experiments/two_room/swap_failures_48k.py summary"""
import os, sys, json, numpy as np, torch
torch.set_num_threads(1)
from jepa.data.random_walks import data_maker, batches, walks_with_rests
from jepa.models.encoders import Encoder
from jepa.models.predictors import Predictor
from jepa.planning.cem import CEM
from jepa.agent import Agent
from jepa.planning.critics import train_td, critic_net
from experiments.two_room.two_room_r0 import TR, tr_start, tr_goal
from experiments.two_room.swap_near_miss import classify, play, VARIANTS
from experiments.two_room.failure_analysis import OUTCOMES

STEPS = 48000
CACHE = "out/cache/e43"


def build(seed):
    """= E42 S48 (training_length.py: same seeds, same order of random draws)."""
    torch.manual_seed(seed)
    world = TR(seed=seed)
    frames, pushes, _ = data_maker(world, 30000)
    agent = Agent(Encoder(world.res, 16), Predictor(16), CEM(), world.action_low, world.action_high, lr=1e-3, arrive_dist=0.0)
    wm = f"{CACHE}/seed{seed}_wm.pt"; cr = f"{CACHE}/seed{seed}_critic.pt"
    if os.path.exists(wm):
        sd = torch.load(wm); agent.encoder.load_state_dict(sd["enc"]); agent.predictor.load_state_dict(sd["pred"])
        critic = critic_net(); critic.load_state_dict(torch.load(cr))
    else:
        agent.train(batches(frames, pushes, batch_size=256), steps=STEPS, verbose=False)
        walks = walks_with_rests(world, 3000)
        critic = train_td(world, agent.encoder, agent.predictor, walks, seed, verbose=False)
        os.makedirs(CACHE, exist_ok=True)
        torch.save(dict(enc=agent.encoder.state_dict(), pred=agent.predictor.state_dict()), wm)
        torch.save(critic.state_dict(), cr)
    return agent, critic


def one_seed(seed):
    agent, critic = build(seed)
    base_all = classify(play(agent, critic, tr_start, tr_goal, False, 300, 30, 0), tr_goal)
    e42 = json.load(open(f"out/e42_seed{seed}.json"))["S48"]
    rates = {k: float((base_all == k).mean()) for k in OUTCOMES}
    match = all(abs(rates[k] - e42[k]) < 1e-9 for k in OUTCOMES)
    target = np.where(base_all != "SUCCESS")[0]
    succ = np.where(base_all == "SUCCESS")[0]
    control = np.random.default_rng(seed).choice(succ, size=min(15, len(succ)), replace=False)
    res = {"target": target.tolist(), "control": control.tolist(), "base_matches_e42": match,
           "kind": base_all[target].tolist()}
    print(f"seed {seed}: {len(target)} target, {len(control)} control; BASE reproduces E42 S48 rates: {match}", flush=True)
    idx = np.r_[target, control]
    for name, (ti, s, el, cs) in VARIANTS.items():
        o = base_all[idx] if name == "BASE" else classify(play(agent, critic, tr_start[idx], tr_goal[idx], ti, s, el, cs), tr_goal[idx])
        res[name] = o.tolist()
        t, c = o[:len(target)], o[len(target):]
        print(f"seed {seed} {name:8s}: target fixed {(t == 'SUCCESS').mean():.0%} | control kept {(c == 'SUCCESS').mean():.0%}", flush=True)
    json.dump(res, open(f"out/e43_seed{seed}.json", "w"))


def summary():
    R = [json.load(open(f"out/e43_seed{s}.json")) for s in range(5)]
    print("E43 SUMMARY: swap test on ALL failures of the 48k agent (pooled over 5 seeds)")
    print(f"  BASE reproduces E42 S48 rates: {[r['base_matches_e42'] for r in R]}")
    kind = np.concatenate([np.array(r["kind"], dtype=object) for r in R])
    nC = sum(len(r["control"]) for r in R)
    print(f"  {len(kind)} target tasks: " + ", ".join(f"{k} {(kind == k).sum()}" for k in OUTCOMES if (kind == k).any())
          + f"; {nC} control tasks\n")
    print(f"  {'variant':9s}" + "".join(f"{k[:11]:>12s}" for k in OUTCOMES) + f"{'control kept':>14s}")
    fix, T = {}, {}
    for v in VARIANTS:
        T[v] = np.concatenate([np.array(r[v][:len(r['target'])], dtype=object) for r in R])
        c = np.concatenate([np.array(r[v][len(r['target']):], dtype=object) for r in R])
        fix[v] = (T[v] == "SUCCESS").mean()
        print(f"  {v:9s}" + "".join(f"{(T[v] == k).mean():12.1%}" for k in OUTCOMES) + f"{(c == 'SUCCESS').mean():14.1%}")
    print("\n  fix rate by BASE failure kind (no rule; small counts)")
    kinds = [k for k in OUTCOMES if k != "SUCCESS" and (kind == k).any()]
    print(f"  {'variant':9s}" + "".join(f"{k[:11] + ' (' + str((kind == k).sum()) + ')':>18s}" for k in kinds))
    for v in VARIANTS:
        print(f"  {v:9s}" + "".join(f"{(T[v][kind == k] == 'SUCCESS').mean():18.0%}" for k in kinds))
    ch = fix["RESEED"]
    print(f"\n  chance fix rate (RESEED) = {ch:.1%}")
    for v, rule in [("TRUE", "PREDICTOR IS A CAUSE"), ("BIG", "SEARCH IS A CAUSE")]:
        ok = fix[v] >= 0.5 and fix[v] >= ch + 0.25
        print(f"  {rule}: {v} fixes {fix[v]:.1%} (need >= 50% and >= {ch + 0.25:.1%}) -> {'YES' if ok else 'NO'}")
    print(f"  CRITIC IS THE MAIN CAUSE: TRUE+BIG fixes {fix['TRUE+BIG']:.1%} (need < 50%) -> "
          f"{'YES' if fix['TRUE+BIG'] < 0.5 else 'NO'}")


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else one_seed(int(sys.argv[1]))
