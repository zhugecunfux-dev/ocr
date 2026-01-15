"""Main trainer class for model training."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from typing import Optional, Dict, Any
from pathlib import Path
import time
import logging

from ..utils import MetricLogger, TensorBoardLogger, WandBLogger
from ..utils.metrics import compute_metrics, accuracy
from ..utils.distributed import is_main_process, all_reduce
from .checkpoint import CheckpointManager
from .optimizer import create_optimizer
from .scheduler import create_scheduler


logger = logging.getLogger(__name__)


class Trainer:
    """
    Main trainer class for Transformer model training.

    Supports:
    - Mixed precision training
    - Gradient accumulation
    - Gradient clipping
    - Distributed training
    - TensorBoard and WandB logging
    - Checkpoint management
    - Early stopping
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader],
        config: Any,
        device: str = "cuda",
        distributed: bool = False,
    ):
        """
        Initialize trainer.

        Args:
            model: Model to train.
            train_dataloader: Training data loader.
            val_dataloader: Validation data loader (optional).
            config: Configuration object.
            device: Device to train on.
            distributed: Whether distributed training is enabled.
        """
        self.model = model.to(device)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config
        self.device = device
        self.distributed = distributed

        # Wrap model for distributed training
        if distributed:
            self.model = nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[torch.cuda.current_device()],
                find_unused_parameters=config.distributed.find_unused_parameters,
            )

        # Create optimizer
        self.optimizer = create_optimizer(
            self.model,
            optimizer_name=config.training.optimizer,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            adam_beta1=config.training.adam_beta1,
            adam_beta2=config.training.adam_beta2,
            adam_epsilon=config.training.adam_epsilon,
        )

        # Create scheduler
        steps_per_epoch = len(train_dataloader)
        self.scheduler = create_scheduler(
            self.optimizer,
            scheduler_name=config.training.scheduler,
            num_epochs=config.training.num_epochs,
            steps_per_epoch=steps_per_epoch,
            warmup_steps=config.training.warmup_steps,
            warmup_ratio=config.training.warmup_ratio,
            d_model=config.model.d_model,
        )

        # Mixed precision training
        self.use_amp = config.training.mixed_precision and device == "cuda"
        self.scaler = GradScaler() if self.use_amp else None

        # Loss function
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=config.model.pad_token_id,
            label_smoothing=config.training.label_smoothing,
        )

        # Checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=config.logging.checkpoint_dir,
            save_total_limit=config.logging.save_total_limit,
            save_best_only=config.logging.save_best_only,
            metric_for_best=config.logging.metric_for_best,
            mode_for_best=config.logging.mode_for_best,
        )

        # Loggers
        self.tb_logger = TensorBoardLogger(
            log_dir=config.logging.tensorboard_dir,
            enabled=config.logging.use_tensorboard and is_main_process(),
        )

        self.wandb_logger = WandBLogger(
            project=config.logging.wandb_project,
            entity=config.logging.wandb_entity,
            name=config.logging.wandb_run_name,
            config=config.to_dict(),
            enabled=config.logging.use_wandb and is_main_process(),
        )

        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.early_stopping_counter = 0

        # Gradient accumulation
        self.gradient_accumulation_steps = config.training.gradient_accumulation_steps

    def train(self):
        """Main training loop."""
        logger.info("Starting training...")
        logger.info(f"  Num epochs: {self.config.training.num_epochs}")
        logger.info(f"  Batch size: {self.config.training.batch_size}")
        logger.info(f"  Gradient accumulation steps: {self.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps: {len(self.train_dataloader) * self.config.training.num_epochs // self.gradient_accumulation_steps}")

        for epoch in range(self.config.training.num_epochs):
            self.current_epoch = epoch

            # Training epoch
            train_metrics = self.train_epoch()

            # Validation epoch
            if self.val_dataloader is not None:
                val_metrics = self.validate()

                # Check for best model
                val_loss = val_metrics.get(self.config.logging.metric_for_best, val_metrics.get('val_loss'))
                is_best = self.checkpoint_manager.update_best_metric(val_loss)

                # Early stopping
                if self.config.training.early_stopping:
                    if is_best:
                        self.early_stopping_counter = 0
                    else:
                        self.early_stopping_counter += 1

                    if self.early_stopping_counter >= self.config.training.early_stopping_patience:
                        logger.info(f"Early stopping triggered after {epoch + 1} epochs")
                        break
            else:
                is_best = False
                val_metrics = {}

            # Save checkpoint
            if is_main_process():
                self.checkpoint_manager.save_checkpoint(
                    model=self.model.module if self.distributed else self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    step=self.global_step,
                    metrics={**train_metrics, **val_metrics},
                    is_best=is_best,
                )

            # Log metrics
            self._log_metrics(epoch, train_metrics, val_metrics)

        logger.info("Training completed!")

        # Close loggers
        self.tb_logger.close()
        self.wandb_logger.finish()

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        metric_logger = MetricLogger()

        epoch_start_time = time.time()

        for batch_idx, batch in enumerate(self.train_dataloader):
            # Move batch to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            # Training step
            loss, metrics = self.training_step(batch, batch_idx)

            # Update metrics
            metric_logger.update(loss=loss.item(), **metrics)

            # Logging
            if (batch_idx + 1) % self.config.logging.log_interval == 0:
                avg_metrics = metric_logger.get_all_avg()
                logger.info(
                    f"Epoch [{self.current_epoch + 1}/{self.config.training.num_epochs}] "
                    f"Step [{batch_idx + 1}/{len(self.train_dataloader)}] "
                    f"Loss: {avg_metrics['loss']:.4f} "
                    f"Acc: {avg_metrics.get('accuracy', 0):.4f} "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.6f}"
                )

                # TensorBoard logging
                if is_main_process():
                    self.tb_logger.log_scalar("train/loss", avg_metrics['loss'], self.global_step)
                    self.tb_logger.log_scalar("train/accuracy", avg_metrics.get('accuracy', 0), self.global_step)
                    self.tb_logger.log_scalar("train/lr", self.optimizer.param_groups[0]['lr'], self.global_step)

        epoch_time = time.time() - epoch_start_time
        avg_metrics = metric_logger.get_all_avg()
        avg_metrics['epoch_time'] = epoch_time

        logger.info(
            f"Epoch [{self.current_epoch + 1}] completed in {epoch_time:.2f}s - "
            f"Avg Loss: {avg_metrics['loss']:.4f} "
            f"Avg Acc: {avg_metrics.get('accuracy', 0):.4f}"
        )

        return avg_metrics

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> tuple:
        """
        Single training step.

        Args:
            batch: Batch of data.
            batch_idx: Batch index.

        Returns:
            Tuple of (loss, metrics).
        """
        # Forward pass
        with autocast(enabled=self.use_amp):
            logits = self.model(
                src=batch['src'],
                tgt=batch['tgt_input'],
                src_key_padding_mask=(batch['src'] == self.config.model.pad_token_id),
                tgt_key_padding_mask=(batch['tgt_input'] == self.config.model.pad_token_id),
            )

            # Compute loss
            loss = self.criterion(
                logits.reshape(-1, logits.size(-1)),
                batch['tgt_output'].reshape(-1),
            )

            # Scale loss for gradient accumulation
            loss = loss / self.gradient_accumulation_steps

        # Backward pass
        if self.use_amp:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        # Optimizer step (with gradient accumulation)
        if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
            # Gradient clipping
            if self.config.training.max_grad_norm > 0:
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.max_grad_norm,
                )

            # Optimizer step
            if self.use_amp:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()

            # Scheduler step
            self.scheduler.step()

            # Zero gradients
            self.optimizer.zero_grad()

            self.global_step += 1

        # Compute metrics
        with torch.no_grad():
            acc = accuracy(logits, batch['tgt_output'], ignore_index=self.config.model.pad_token_id)

        metrics = {'accuracy': acc}

        return loss * self.gradient_accumulation_steps, metrics

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate model."""
        self.model.eval()
        metric_logger = MetricLogger()

        for batch in self.val_dataloader:
            # Move batch to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            # Forward pass
            with autocast(enabled=self.use_amp):
                logits = self.model(
                    src=batch['src'],
                    tgt=batch['tgt_input'],
                    src_key_padding_mask=(batch['src'] == self.config.model.pad_token_id),
                    tgt_key_padding_mask=(batch['tgt_input'] == self.config.model.pad_token_id),
                )

                # Compute loss
                loss = self.criterion(
                    logits.reshape(-1, logits.size(-1)),
                    batch['tgt_output'].reshape(-1),
                )

            # Compute metrics
            acc = accuracy(logits, batch['tgt_output'], ignore_index=self.config.model.pad_token_id)

            # Update metrics
            metric_logger.update(val_loss=loss.item(), val_accuracy=acc)

        # Get average metrics
        avg_metrics = metric_logger.get_all_avg()

        logger.info(
            f"Validation - Loss: {avg_metrics['val_loss']:.4f} "
            f"Acc: {avg_metrics['val_accuracy']:.4f}"
        )

        return avg_metrics

    def _log_metrics(self, epoch: int, train_metrics: Dict, val_metrics: Dict):
        """Log metrics to TensorBoard and WandB."""
        if not is_main_process():
            return

        # TensorBoard
        for key, value in train_metrics.items():
            self.tb_logger.log_scalar(f"train/{key}", value, epoch)

        for key, value in val_metrics.items():
            self.tb_logger.log_scalar(f"val/{key}", value, epoch)

        # WandB
        metrics = {f"train/{k}": v for k, v in train_metrics.items()}
        metrics.update({f"val/{k}": v for k, v in val_metrics.items()})
        metrics['epoch'] = epoch
        self.wandb_logger.log(metrics, step=epoch)

    def resume_from_checkpoint(self, checkpoint_path: str):
        """Resume training from checkpoint."""
        logger.info(f"Resuming from checkpoint: {checkpoint_path}")

        checkpoint = self.checkpoint_manager.load_checkpoint(
            checkpoint_path,
            model=self.model.module if self.distributed else self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            device=self.device,
        )

        self.current_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('step', 0)

        logger.info(f"Resumed from epoch {self.current_epoch}, step {self.global_step}")
