"""Distributed training utilities."""

import os
import torch
import torch.distributed as dist
from typing import Optional, Any
import logging


logger = logging.getLogger(__name__)


def setup_distributed(
    backend: str = "nccl",
    init_method: str = "env://",
    world_size: Optional[int] = None,
    rank: Optional[int] = None,
) -> bool:
    """
    Setup distributed training environment.

    Args:
        backend: Distributed backend (nccl, gloo, mpi).
        init_method: Initialization method.
        world_size: Total number of processes.
        rank: Rank of current process.

    Returns:
        True if distributed training is enabled, False otherwise.
    """
    # Check if already initialized
    if dist.is_initialized():
        logger.warning("Distributed training already initialized")
        return True

    # Get environment variables if not provided
    if world_size is None:
        world_size = int(os.environ.get("WORLD_SIZE", 1))

    if rank is None:
        rank = int(os.environ.get("RANK", 0))

    # Only initialize if world_size > 1
    if world_size <= 1:
        logger.info("Single process training - distributed disabled")
        return False

    try:
        # Initialize process group
        dist.init_process_group(
            backend=backend,
            init_method=init_method,
            world_size=world_size,
            rank=rank,
        )

        # Set CUDA device for this process
        if torch.cuda.is_available() and backend == "nccl":
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            torch.cuda.set_device(local_rank)
            logger.info(f"Process rank {rank}, local rank {local_rank}, world size {world_size}")

        logger.info(f"Distributed training initialized with {backend} backend")
        return True

    except Exception as e:
        logger.error(f"Failed to initialize distributed training: {e}")
        return False


def cleanup_distributed():
    """Cleanup distributed training environment."""
    if dist.is_initialized():
        dist.destroy_process_group()
        logger.info("Distributed training cleaned up")


def get_rank() -> int:
    """Get current process rank."""
    if dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    """Get total number of processes."""
    if dist.is_initialized():
        return dist.get_world_size()
    return 1


def get_local_rank() -> int:
    """Get local rank within a node."""
    if dist.is_initialized():
        return int(os.environ.get("LOCAL_RANK", 0))
    return 0


def is_main_process() -> bool:
    """Check if current process is the main process."""
    return get_rank() == 0


def barrier():
    """Synchronization barrier across all processes."""
    if dist.is_initialized():
        dist.barrier()


def all_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM) -> torch.Tensor:
    """
    All-reduce tensor across all processes.

    Args:
        tensor: Tensor to reduce.
        op: Reduction operation.

    Returns:
        Reduced tensor.
    """
    if dist.is_initialized():
        dist.all_reduce(tensor, op=op)
    return tensor


def all_gather(tensor: torch.Tensor) -> torch.Tensor:
    """
    Gather tensors from all processes.

    Args:
        tensor: Tensor to gather.

    Returns:
        Concatenated tensor from all processes.
    """
    if not dist.is_initialized():
        return tensor

    world_size = get_world_size()
    tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(tensor_list, tensor)

    return torch.cat(tensor_list, dim=0)


def broadcast(tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
    """
    Broadcast tensor from source process to all processes.

    Args:
        tensor: Tensor to broadcast.
        src: Source rank.

    Returns:
        Broadcasted tensor.
    """
    if dist.is_initialized():
        dist.broadcast(tensor, src=src)
    return tensor


def reduce_dict(input_dict: dict, average: bool = True) -> dict:
    """
    Reduce dictionary of tensors across all processes.

    Args:
        input_dict: Dictionary of tensors.
        average: Whether to average the values.

    Returns:
        Reduced dictionary.
    """
    if not dist.is_initialized():
        return input_dict

    world_size = get_world_size()
    if world_size == 1:
        return input_dict

    reduced_dict = {}
    for key, value in input_dict.items():
        if isinstance(value, torch.Tensor):
            value = value.clone()
            all_reduce(value)
            if average:
                value /= world_size
            reduced_dict[key] = value
        elif isinstance(value, (int, float)):
            tensor = torch.tensor(value, dtype=torch.float32)
            if torch.cuda.is_available():
                tensor = tensor.cuda()
            all_reduce(tensor)
            if average:
                tensor /= world_size
            reduced_dict[key] = tensor.item()
        else:
            reduced_dict[key] = value

    return reduced_dict


def save_on_master(state: dict, filepath: str):
    """
    Save state only on main process.

    Args:
        state: State dictionary to save.
        filepath: Path to save file.
    """
    if is_main_process():
        torch.save(state, filepath)
        logger.info(f"Saved checkpoint to {filepath}")


def print_on_master(*args, **kwargs):
    """Print only on main process."""
    if is_main_process():
        print(*args, **kwargs)


def log_on_master(logger_obj: logging.Logger, message: str, level: str = "info"):
    """Log only on main process."""
    if is_main_process():
        getattr(logger_obj, level)(message)


class DistributedSamplerWrapper:
    """Wrapper for creating distributed sampler."""

    @staticmethod
    def create_sampler(dataset, shuffle: bool = True, seed: int = 0):
        """
        Create distributed sampler if needed.

        Args:
            dataset: Dataset to sample from.
            shuffle: Whether to shuffle data.
            seed: Random seed.

        Returns:
            Sampler instance or None.
        """
        if dist.is_initialized():
            from torch.utils.data.distributed import DistributedSampler
            return DistributedSampler(
                dataset,
                num_replicas=get_world_size(),
                rank=get_rank(),
                shuffle=shuffle,
                seed=seed,
            )
        return None


def setup_for_distributed(is_master: bool):
    """
    Disable printing when not in master process.

    Args:
        is_master: Whether current process is master.
    """
    import builtins as __builtin__

    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def init_distributed_mode(args):
    """
    Initialize distributed mode from arguments.

    Args:
        args: Arguments object with distributed settings.

    Returns:
        Updated arguments.
    """
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ['WORLD_SIZE'])
        args.local_rank = int(os.environ['LOCAL_RANK'])
    elif 'SLURM_PROCID' in os.environ:
        # SLURM environment
        args.rank = int(os.environ['SLURM_PROCID'])
        args.local_rank = args.rank % torch.cuda.device_count()
    else:
        print('Not using distributed mode')
        args.distributed = False
        return args

    args.distributed = True

    torch.cuda.set_device(args.local_rank)
    args.dist_backend = 'nccl'

    print(f'| distributed init (rank {args.rank}): env://', flush=True)

    torch.distributed.init_process_group(
        backend=args.dist_backend,
        init_method='env://',
        world_size=args.world_size,
        rank=args.rank
    )

    torch.distributed.barrier()
    setup_for_distributed(args.rank == 0)

    return args
