"""Checkpoint management utilities."""

import torch
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List
import logging


logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manage model checkpoints."""

    def __init__(
        self,
        checkpoint_dir: str,
        save_total_limit: int = 5,
        save_best_only: bool = False,
        metric_for_best: str = "val_loss",
        mode_for_best: str = "min",
    ):
        """
        Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to save checkpoints.
            save_total_limit: Maximum number of checkpoints to keep.
            save_best_only: Whether to only save the best checkpoint.
            metric_for_best: Metric to use for determining best checkpoint.
            mode_for_best: Mode for best metric ('min' or 'max').
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.save_total_limit = save_total_limit
        self.save_best_only = save_best_only
        self.metric_for_best = metric_for_best
        self.mode_for_best = mode_for_best

        self.checkpoints = []
        self.best_metric = float('inf') if mode_for_best == 'min' else float('-inf')
        self.best_checkpoint_path = None

    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        epoch: int,
        step: int,
        metrics: Optional[Dict[str, float]] = None,
        is_best: bool = False,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Save checkpoint.

        Args:
            model: Model to save.
            optimizer: Optimizer to save.
            scheduler: Learning rate scheduler to save.
            epoch: Current epoch.
            step: Current step.
            metrics: Metrics dictionary.
            is_best: Whether this is the best checkpoint.
            extra_state: Additional state to save.

        Returns:
            Path to saved checkpoint.
        """
        # Prepare checkpoint state
        checkpoint = {
            'epoch': epoch,
            'step': step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics or {},
        }

        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()

        if extra_state is not None:
            checkpoint.update(extra_state)

        # Save checkpoint
        checkpoint_name = f"checkpoint_epoch_{epoch}_step_{step}.pt"
        checkpoint_path = self.checkpoint_dir / checkpoint_name

        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint to {checkpoint_path}")

        # Update checkpoint list
        self.checkpoints.append((checkpoint_path, epoch, step))

        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            shutil.copy(checkpoint_path, best_path)
            self.best_checkpoint_path = best_path
            logger.info(f"Saved best checkpoint to {best_path}")

        # Clean up old checkpoints
        if not self.save_best_only:
            self._cleanup_checkpoints()

        return str(checkpoint_path)

    def _cleanup_checkpoints(self):
        """Remove old checkpoints based on save_total_limit."""
        if len(self.checkpoints) > self.save_total_limit:
            # Sort by step
            self.checkpoints.sort(key=lambda x: x[2])

            # Remove oldest checkpoints
            while len(self.checkpoints) > self.save_total_limit:
                old_checkpoint_path, _, _ = self.checkpoints.pop(0)
                if old_checkpoint_path.exists():
                    old_checkpoint_path.unlink()
                    logger.info(f"Removed old checkpoint: {old_checkpoint_path}")

    def load_checkpoint(
        self,
        checkpoint_path: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """
        Load checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file.
            model: Model to load state into.
            optimizer: Optimizer to load state into (optional).
            scheduler: Scheduler to load state into (optional).
            device: Device to load checkpoint to.

        Returns:
            Checkpoint dictionary with metadata.
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=device)

        # Load model state
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Loaded model from {checkpoint_path}")

        # Load optimizer state
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            logger.info("Loaded optimizer state")

        # Load scheduler state
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            logger.info("Loaded scheduler state")

        return checkpoint

    def get_latest_checkpoint(self) -> Optional[str]:
        """Get path to latest checkpoint."""
        if not self.checkpoints:
            return None

        latest_checkpoint = max(self.checkpoints, key=lambda x: x[2])
        return str(latest_checkpoint[0])

    def get_best_checkpoint(self) -> Optional[str]:
        """Get path to best checkpoint."""
        if self.best_checkpoint_path is not None and self.best_checkpoint_path.exists():
            return str(self.best_checkpoint_path)
        return None

    def update_best_metric(self, metric_value: float) -> bool:
        """
        Update best metric and return True if this is a new best.

        Args:
            metric_value: Current metric value.

        Returns:
            True if this is a new best, False otherwise.
        """
        is_best = False

        if self.mode_for_best == 'min':
            if metric_value < self.best_metric:
                self.best_metric = metric_value
                is_best = True
        else:  # max
            if metric_value > self.best_metric:
                self.best_metric = metric_value
                is_best = True

        return is_best

    def list_checkpoints(self) -> List[str]:
        """List all available checkpoints."""
        return [str(path) for path, _, _ in self.checkpoints]
