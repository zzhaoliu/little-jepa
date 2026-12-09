import torch
from jepa.tools.device import pick, sync, gpu_memory_gb


def test_pick_is_a_device_torch_accepts():
    dev = pick()
    assert dev in ("cuda", "mps", "cpu")
    assert torch.zeros(1).to(dev).device.type == dev


def test_cpu_sync_and_memory_are_harmless():
    sync("cpu")
    assert gpu_memory_gb("cpu") == 0.0
