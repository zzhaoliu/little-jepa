import numpy as np
from jepa.data.push_t import split_episodes, windows, MOVE_SCALE


def test_split_episodes_keeps_frames_and_moves_aligned():
    L = np.array([4, 6]); fr = np.arange(10)[:, None, None, None].repeat(3, 1).astype(np.uint8)   # frame value = row index
    ac = np.arange(8, dtype=float)[:, None].repeat(2, 1)                                          # move value = its index
    parts = split_episodes(dict(frames=fr, actions=ac, length=L))
    assert [p["frames"].shape[1] for p in parts] == [4, 6] and [p["actions"].shape[1] for p in parts] == [3, 5]
    assert parts[1]["frames"][0, 0, 0, 0, 0] == 4 and parts[1]["actions"][0, 0, 0] == 3
    f, m = next(windows(parts, 64, P=2, rng=np.random.default_rng(0)))
    assert f.shape == (64, 3, 3, 1, 1) and m.shape == (64, 2, 2)
    # within a window: frames are consecutive and never cross an episode boundary; move k sits between frames k and k+1
    v = np.round(f[:, :, 0, 0, 0] * 255).astype(int); mv = np.round(m[:, :, 0] * MOVE_SCALE).astype(int)
    assert (np.diff(v, axis=1) == 1).all() and not ((v[:, 0] < 4) & (v[:, 2] >= 4)).any()
    ep = (v[:, 0] >= 4).astype(int)
    assert (mv[:, 0] == v[:, 0] - ep).all()


def test_windows_seq_frames_fs_apart_and_blocks_follow_frames():
    from jepa.data.push_t import windows_seq
    fr = np.arange(21)[None, :, None, None, None].repeat(3, 2).astype(np.uint8); ac = np.arange(20, dtype=float)[None, :, None].repeat(2, 2)
    f, m = next(windows_seq(dict(frames=fr, actions=ac), 32, n_frames=4, fs=5, rng=np.random.default_rng(0)))
    v = np.round(f[:, :, 0, 0, 0] * 255).astype(int); mv = np.round(m * MOVE_SCALE).astype(int)
    assert f.shape == (32, 4, 3, 1, 1) and m.shape == (32, 3, 10) and (np.diff(v, axis=1) == 5).all()
    assert (mv[:, :, 0] == v[:, :3]).all() and (mv[:, :, 8] == v[:, :3] + 4).all()      # block i = moves t_i .. t_i + 4
