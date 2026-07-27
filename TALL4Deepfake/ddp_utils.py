# ddp_utils.py
import os
import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler

def setup_distributed():
    """Return (is_distributed, local_rank, world_size). Will set CUDA device."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_distributed = world_size > 1 and dist.is_available()
    if is_distributed and not dist.is_initialized():
        # torchrun 会自动设置 RANK / LOCAL_RANK / WORLD_SIZE
        backend = "nccl"
        dist.init_process_group(backend=backend, timeout=torch.distributed.constants.default_pg_timeout)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return is_distributed, local_rank, world_size

def cleanup_distributed():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

def is_main_process():
    if not (dist.is_available() and dist.is_initialized()):
        return True
    return dist.get_rank() == 0

def wrap_model_ddp(model, local_rank, find_unused=False):
    model = model.cuda(local_rank)
    if dist.is_available() and dist.is_initialized():
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=find_unused, broadcast_buffers=False)
    return model

def build_loader_ddp(dataset, batch_size, workers=8, is_train=True):
    """Return (loader, sampler). Use DistributedSampler when in DDP."""
    if dist.is_available() and dist.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=is_train, drop_last=is_train)
        shuffle = False
    else:
        sampler = None
        shuffle = is_train

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=(workers > 0),
        prefetch_factor=(4 if workers > 0 else None),
        drop_last=is_train,
    )
    return loader, sampler

def set_epoch_if_distributed(sampler, epoch):
    if sampler is not None:
        sampler.set_epoch(epoch)
