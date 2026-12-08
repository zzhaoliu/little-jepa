import numpy as np, torch
from jepa.models.world_model import WorldModel
from jepa.data.push_t import windows, prefetch


def _data():
    rng = np.random.default_rng(0)
    return dict(frames=rng.integers(0, 255, (6, 9, 3, 64, 64), dtype=np.uint8), actions=rng.uniform(-100, 100, (6, 8, 2)))


def test_fast_step_and_prefetch_give_identical_weights():
    out = []
    for stats, pre in ((True, False), (False, True)):
        torch.manual_seed(0); wm = WorldModel(device="cpu")
        it = windows(_data(), 16, rng=np.random.default_rng(1)); it = prefetch(it) if pre else it
        for _ in range(5):
            f, m = (torch.from_numpy(x) for x in next(it)); wm.step(f, m, stats=stats)
        out.append(torch.cat([p.detach().flatten() for p in list(wm.enc.parameters()) + list(wm.pred.parameters())]))
    assert torch.equal(out[0], out[1])
