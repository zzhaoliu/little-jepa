"""Which device to train on, and how to wait for it (2026-12-09, for the cloud GPU: docs/CLOUD-GPU.md).
One home for what differs between the Mac (Apple GPU, "mps"), a rented NVIDIA machine ("cuda") and a plain CPU.
New scripts use these instead of writing "mps" or torch.mps.* themselves (old scripts are switched when rerun)."""
import torch


def pick():
    """The best device here: "cuda" (NVIDIA, cloud), else "mps" (the Mac's GPU), else "cpu"."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(dev):
    """Wait until the GPU has finished the queued work (GPU calls return before the work is done, so a timer
    without this measures only the queueing). Does nothing on the CPU."""
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


def gpu_memory_gb(dev):
    """GPU memory in GB: on cuda the peak this process allocated; on mps what the driver holds now; 0 on the CPU."""
    if dev == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    if dev == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    return 0.0
