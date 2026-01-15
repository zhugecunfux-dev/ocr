"""DataLoader utilities."""

import torch
from torch.utils.data import DataLoader, DistributedSampler
from typing import Optional
from .dataset import Seq2SeqDataset, collate_fn


def create_dataloader(
    dataset: Seq2SeqDataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = False,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 42,
) -> DataLoader:
    """
    Create DataLoader with optional distributed sampling.

    Args:
        dataset: Dataset instance.
        batch_size: Batch size.
        shuffle: Whether to shuffle data.
        num_workers: Number of data loading workers.
        pin_memory: Whether to pin memory.
        drop_last: Whether to drop last incomplete batch.
        distributed: Whether to use distributed sampler.
        rank: Process rank for distributed training.
        world_size: Total number of processes.
        seed: Random seed for shuffling.

    Returns:
        DataLoader instance.
    """
    sampler = None

    if distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
        )
        shuffle = False  # Sampler handles shuffling

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_fn,
    )

    return dataloader
