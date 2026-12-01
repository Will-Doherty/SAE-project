from contextlib import contextmanager
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


@contextmanager
def training_group(cfg):
    """torchrun supplies the global rank and the GPU index on each node."""
    cuda = cfg.device == "cuda"
    if cuda:
        if cfg.world_size > 1 or "LOCAL_RANK" in os.environ:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        if cfg.bf16 and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("BF16 training requires a GPU with native BF16 support")
    if cfg.world_size == 1:
        yield 0, None
        return

    dist.init_process_group("nccl" if cuda else "gloo")
    try:
        checkpoint_group = dist.new_group(backend="gloo") if cuda else dist.group.WORLD
        yield dist.get_rank(), checkpoint_group
    finally:
        dist.destroy_process_group()


def wrap_sae(sae, cfg):
    if cfg.world_size == 1:
        return sae
    device_ids = [torch.cuda.current_device()] if cfg.device.startswith("cuda") else None
    return DistributedDataParallel(sae, device_ids=device_ids, broadcast_buffers=False)


def unwrapped_sae(sae):
    if isinstance(sae, DistributedDataParallel):
        sae = sae.module
    return getattr(sae, "_orig_mod", sae)
