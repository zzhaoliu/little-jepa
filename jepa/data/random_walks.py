"""Data: make plain sequences (sim only), and cut observations out of them.

Contract: docs/archive/CONTRACTS.md, section "Data". numpy float32, batch-first. See docs/archive/STORIES.md, story 1.
A record = frames [A, B, C], pushes [p, q], states (answer key). Each frame stored once.
"""
import numpy as np


def data_maker(world, n_records, n_pushes=2):
    """Sim only. Shared by every sim world: asks the world, assumes nothing about it.

    sample a state -> render A -> hold push p for ticks_per_act -> render B
                              -> hold push q for ticks_per_act -> render C ...
    -> frames (n, P+1, res, res), pushes (n, P, 2), states (n, P+1, 4); P = n_pushes.
    P = 2 (default): [A, B, C], one prediction step. P = K+1 allows a chain of K steps (E23).
    """
    state = world.sample_states(n_records)         # any position, any speed: corners too
    states, pushes = [state], []
    for _ in range(n_pushes):
        push = world.sample_actions(n_records)     # a random push, inside the world's box
        for _ in range(world.ticks_per_act):       # held for k ticks, like respond does
            state = world.step(state, push)
        states.append(state)
        pushes.append(push)
    states = np.stack(states, axis=1)              # (n, P+1, 4)
    frames = np.stack([world.render(states[:, t]) for t in range(n_pushes + 1)], axis=1)
    return frames, np.stack(pushes, axis=1), states


def cut_observations(frames, pushes):
    """Slice overlapping observations out of a batch of records (convention 7).

    frames (N, 3, res, res), pushes (N, 2, 2) ->
      obs_now  = (frames (N, 2, res, res) = [A, B], prev_push (N, 2) = p)
      obs_next = (frames (N, 2, res, res) = [B, C], prev_push (N, 2) = q)
      push     = q (N, 2), the action the predictor gets
    Written with the frames-per-observation as a parameter, never fixed indices.
    """
    n = frames.shape[1] - 1                        # frames per observation (2), read from the data
    obs_now = (frames[:, :n], pushes[:, n - 2])    # [A, B] + the push that led to B
    obs_next = (frames[:, 1:], pushes[:, n - 1])   # [B, C] + the push that led to C
    return obs_now, obs_next, pushes[:, n - 1]     # the predictor gets that same push


def batches(frames, pushes, batch_size, rng=None):
    """Loader: endless iterator of random batches of records (numpy, nothing converted).
    frames (n, 3, res, res), pushes (n, 2, 2) -> yields (frames (B, 3, res, res), pushes (B, 2, 2)).
    States are NOT passed in: training never sees them."""
    rng = rng if rng is not None else np.random.default_rng(0)
    while True:                                    # endless: the trainer decides how many steps
        i = rng.integers(0, len(frames), batch_size)
        yield frames[i], pushes[i]


def walks_with_rests(world, n_walks=3000, T=30, p_rest=0.15, rest=3):
    """Sim only. Random walks that sometimes REST: before each push, a p_rest chance to start
    `rest` zero pushes in a row. After a rest the body is still, and the agent knows it from its
    own pushes, so that moment can serve as a "there and still" goal (the critic's data, E13).
    -> states (n_walks, T+1, 4), pushes (n_walks, T, 2)."""
    s = world.sample_states(n_walks); states, acts = [s], []
    rest_left = np.zeros(n_walks, int)
    for _ in range(T):
        rest_left[(rest_left == 0) & (world.rng.random(n_walks) < p_rest)] = rest
        a = world.sample_actions(n_walks)
        a[rest_left > 0] = 0
        rest_left = np.maximum(rest_left - 1, 0)
        for _ in range(world.ticks_per_act):
            s = world.step(s, a)
        states.append(s); acts.append(a)
    return np.stack(states, 1), np.stack(acts, 1)
