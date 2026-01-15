"""Learning rate scheduler utilities."""

import math
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    LambdaLR,
    CosineAnnealingLR,
    ReduceLROnPlateau,
    _LRScheduler,
)
from typing import Optional


class WarmupScheduler(_LRScheduler):
    """Learning rate scheduler with warmup."""

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        base_scheduler: Optional[_LRScheduler] = None,
        last_epoch: int = -1,
    ):
        """
        Initialize warmup scheduler.

        Args:
            optimizer: Optimizer to schedule.
            warmup_steps: Number of warmup steps.
            base_scheduler: Base scheduler to use after warmup.
            last_epoch: Last epoch number.
        """
        self.warmup_steps = warmup_steps
        self.base_scheduler = base_scheduler
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        """Get learning rate."""
        if self._step_count <= self.warmup_steps:
            # Linear warmup
            warmup_factor = self._step_count / max(1, self.warmup_steps)
            return [base_lr * warmup_factor for base_lr in self.base_lrs]
        elif self.base_scheduler is not None:
            # Use base scheduler
            return self.base_scheduler.get_last_lr()
        else:
            # Constant learning rate
            return self.base_lrs

    def step(self, epoch=None):
        """Step scheduler."""
        super().step(epoch)
        if self.base_scheduler is not None and self._step_count > self.warmup_steps:
            self.base_scheduler.step()


class NoamScheduler(_LRScheduler):
    """
    Noam learning rate scheduler from "Attention Is All You Need".

    lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))
    """

    def __init__(
        self,
        optimizer: Optimizer,
        d_model: int,
        warmup_steps: int = 4000,
        last_epoch: int = -1,
    ):
        """
        Initialize Noam scheduler.

        Args:
            optimizer: Optimizer to schedule.
            d_model: Model dimension.
            warmup_steps: Number of warmup steps.
            last_epoch: Last epoch number.
        """
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        """Get learning rate."""
        step = max(1, self._step_count)
        scale = self.d_model ** (-0.5) * min(
            step ** (-0.5),
            step * self.warmup_steps ** (-1.5)
        )
        return [base_lr * scale for base_lr in self.base_lrs]


def create_scheduler(
    optimizer: Optimizer,
    scheduler_name: str = "cosine",
    num_training_steps: Optional[int] = None,
    warmup_steps: int = 0,
    warmup_ratio: float = 0.0,
    num_epochs: int = 100,
    steps_per_epoch: Optional[int] = None,
    d_model: int = 512,
    **kwargs,
) -> _LRScheduler:
    """
    Create learning rate scheduler.

    Args:
        optimizer: Optimizer to schedule.
        scheduler_name: Scheduler name ('cosine', 'linear', 'constant', 'plateau', 'noam').
        num_training_steps: Total number of training steps.
        warmup_steps: Number of warmup steps (overrides warmup_ratio if > 0).
        warmup_ratio: Warmup ratio (fraction of total steps).
        num_epochs: Number of training epochs.
        steps_per_epoch: Steps per epoch.
        d_model: Model dimension (for Noam scheduler).
        **kwargs: Additional scheduler arguments.

    Returns:
        Learning rate scheduler.
    """
    scheduler_name = scheduler_name.lower()

    # Calculate warmup steps
    if warmup_steps == 0 and warmup_ratio > 0:
        if num_training_steps is not None:
            warmup_steps = int(num_training_steps * warmup_ratio)
        elif steps_per_epoch is not None:
            warmup_steps = int(num_epochs * steps_per_epoch * warmup_ratio)

    # Create base scheduler
    if scheduler_name == "cosine":
        if num_training_steps is None and steps_per_epoch is not None:
            num_training_steps = num_epochs * steps_per_epoch

        if num_training_steps is None:
            raise ValueError("num_training_steps or steps_per_epoch must be provided for cosine scheduler")

        base_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=num_training_steps - warmup_steps,
            **kwargs,
        )

    elif scheduler_name == "linear":
        if num_training_steps is None and steps_per_epoch is not None:
            num_training_steps = num_epochs * steps_per_epoch

        if num_training_steps is None:
            raise ValueError("num_training_steps or steps_per_epoch must be provided for linear scheduler")

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            return max(0.0, (num_training_steps - step) / max(1, num_training_steps - warmup_steps))

        return LambdaLR(optimizer, lr_lambda)

    elif scheduler_name == "constant":
        base_scheduler = None

    elif scheduler_name == "plateau":
        return ReduceLROnPlateau(optimizer, mode='min', **kwargs)

    elif scheduler_name == "noam":
        return NoamScheduler(optimizer, d_model=d_model, warmup_steps=warmup_steps)

    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")

    # Add warmup if needed
    if warmup_steps > 0:
        scheduler = WarmupScheduler(optimizer, warmup_steps, base_scheduler)
    elif base_scheduler is not None:
        scheduler = base_scheduler
    else:
        # Constant LR
        scheduler = LambdaLR(optimizer, lambda step: 1.0)

    return scheduler
