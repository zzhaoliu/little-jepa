"""Data: make plain sequences (sim only), and cut observations out of them.

Contract: CONTRACTS.md, section "Data". numpy float32, batch-first. See STORIES.md, story 1.
A record = frames [A, B, C], pushes [p, q], states (answer key). Each frame stored once.
"""
import numpy as np


def data_maker(world, n_records):
    """Sim only. Shared by every sim world: asks the world, assumes nothing about it.

    sample a state -> render A -> hold push p for ticks_per_act -> render B
                              -> hold push q for ticks_per_act -> render C
    -> frames (n, 3, res, res), pushes (n, 2, 2) = [p, q], states (n, 3, 4) at A, B, C
    """
    raise NotImplementedError


def cut_observations(frames, pushes):
    """Slice overlapping observations out of a batch of records (convention 7).

    frames (N, 3, res, res), pushes (N, 2, 2) ->
      obs_now  = (frames (N, 2, res, res) = [A, B], prev_push (N, 2) = p)
      obs_next = (frames (N, 2, res, res) = [B, C], prev_push (N, 2) = q)
      push     = q (N, 2), the action the predictor gets
    Written with the frames-per-observation as a parameter, never fixed indices.
    """
    raise NotImplementedError


def batches(frames, pushes, batch_size, rng=None):
    """Loader: endless iterator of random batches of records (numpy, nothing converted).
    frames (n, 3, res, res), pushes (n, 2, 2) -> yields (frames (B, 3, res, res), pushes (B, 2, 2)).
    States are NOT passed in: training never sees them."""
    raise NotImplementedError
