"""Opt-in diagnostics and CPU synchronization for multi-GPU adapter training."""
import os
import time

import torch
import torch.distributed as dist


_START = time.monotonic()


def trace(event):
    """Report completed work on this rank without introducing a collective."""
    if os.getenv("HOI_TRACE") != "1":
        return
    memory = ""
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
        memory = (f" allocated={torch.cuda.memory_allocated() / 2**20:.0f}MiB"
                  f" peak={torch.cuda.max_memory_allocated() / 2**20:.0f}MiB")
    print(f"[rank{os.getenv('RANK', '0')} +{time.monotonic() - _START:.1f}s] {event}{memory}", flush=True)


@torch.no_grad()
def sync_adapter_cpu(params, *, gradients):
    """Use one Gloo collective for the ordered FP32 adapter, never the frozen parent."""
    tensors = [p.grad if gradients else p for p in params]
    if any(t is None for t in tensors):
        raise RuntimeError("Missing LoRA gradient during CPU synchronization")
    flat = torch.cat([t.reshape(-1) for t in tensors])
    host = flat.cpu()
    if gradients:
        dist.all_reduce(host)
        host.div_(dist.get_world_size())
    else:
        dist.broadcast(host, src=0)
    if flat.is_cuda:
        flat.copy_(host)
    for target, part in zip(tensors, flat.split([t.numel() for t in tensors])):
        target.copy_(part.view_as(target))
