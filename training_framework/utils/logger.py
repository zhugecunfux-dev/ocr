"""Logging utilities for training framework."""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


class ColoredFormatter(logging.Formatter):
    """Colored log formatter for better readability."""

    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Magenta
    }
    RESET = '\033[0m'

    def format(self, record):
        """Format log record with colors."""
        log_color = self.COLORS.get(record.levelname, self.RESET)
        record.levelname = f"{log_color}{record.levelname}{self.RESET}"
        record.name = f"\033[34m{record.name}{self.RESET}"  # Blue
        return super().format(record)


def setup_logger(
    name: str = "transformer",
    log_level: str = "INFO",
    log_dir: Optional[str] = None,
    log_file: Optional[str] = None,
    use_color: bool = True,
) -> logging.Logger:
    """
    Set up logger with console and file handlers.

    Args:
        name: Logger name.
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_dir: Directory to save log files. If None, no file logging.
        log_file: Log file name. If None, use timestamp.
        use_color: Whether to use colored output for console.

    Returns:
        Configured logger.

    Example:
        >>> logger = setup_logger("training", log_level="INFO", log_dir="logs")
        >>> logger.info("Training started")
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper()))
    logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper()))

    if use_color:
        console_format = ColoredFormatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
    else:
        console_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        if log_file is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_file = f"{name}_{timestamp}.log"

        file_handler = logging.FileHandler(log_dir / log_file)
        file_handler.setLevel(getattr(logging, log_level.upper()))

        file_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get existing logger by name.

    Args:
        name: Logger name.

    Returns:
        Logger instance.
    """
    return logging.getLogger(name)


class TensorBoardLogger:
    """TensorBoard logging wrapper."""

    def __init__(self, log_dir: str, enabled: bool = True):
        """
        Initialize TensorBoard logger.

        Args:
            log_dir: Directory for TensorBoard logs.
            enabled: Whether to enable logging.
        """
        self.enabled = enabled
        self.writer = None

        if enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir)
            except ImportError:
                logging.warning("TensorBoard not available. Install with: pip install tensorboard")
                self.enabled = False

    def log_scalar(self, tag: str, value: float, step: int):
        """Log scalar value."""
        if self.enabled and self.writer:
            self.writer.add_scalar(tag, value, step)

    def log_scalars(self, main_tag: str, tag_scalar_dict: dict, step: int):
        """Log multiple scalars."""
        if self.enabled and self.writer:
            self.writer.add_scalars(main_tag, tag_scalar_dict, step)

    def log_histogram(self, tag: str, values, step: int):
        """Log histogram of values."""
        if self.enabled and self.writer:
            self.writer.add_histogram(tag, values, step)

    def log_text(self, tag: str, text: str, step: int):
        """Log text."""
        if self.enabled and self.writer:
            self.writer.add_text(tag, text, step)

    def log_figure(self, tag: str, figure, step: int):
        """Log matplotlib figure."""
        if self.enabled and self.writer:
            self.writer.add_figure(tag, figure, step)

    def close(self):
        """Close writer."""
        if self.enabled and self.writer:
            self.writer.close()


class WandBLogger:
    """Weights & Biases logging wrapper."""

    def __init__(
        self,
        project: str,
        entity: Optional[str] = None,
        name: Optional[str] = None,
        config: Optional[dict] = None,
        enabled: bool = True,
    ):
        """
        Initialize WandB logger.

        Args:
            project: WandB project name.
            entity: WandB entity (username or team).
            name: Run name.
            config: Configuration dictionary to log.
            enabled: Whether to enable logging.
        """
        self.enabled = enabled

        if enabled:
            try:
                import wandb
                self.wandb = wandb
                self.run = wandb.init(
                    project=project,
                    entity=entity,
                    name=name,
                    config=config,
                )
            except ImportError:
                logging.warning("WandB not available. Install with: pip install wandb")
                self.enabled = False

    def log(self, metrics: dict, step: Optional[int] = None):
        """Log metrics."""
        if self.enabled:
            self.wandb.log(metrics, step=step)

    def log_model(self, path: str, name: str):
        """Log model artifact."""
        if self.enabled:
            artifact = self.wandb.Artifact(name, type='model')
            artifact.add_file(path)
            self.run.log_artifact(artifact)

    def finish(self):
        """Finish run."""
        if self.enabled:
            self.wandb.finish()


class MetricLogger:
    """Simple metric logger for tracking training metrics."""

    def __init__(self):
        """Initialize metric logger."""
        self.metrics = {}
        self.history = {}

    def update(self, **kwargs):
        """Update metrics with new values."""
        for key, value in kwargs.items():
            if key not in self.metrics:
                self.metrics[key] = []
                self.history[key] = []
            self.metrics[key].append(value)

    def get_avg(self, key: str) -> float:
        """Get average of metric."""
        if key not in self.metrics or len(self.metrics[key]) == 0:
            return 0.0
        return sum(self.metrics[key]) / len(self.metrics[key])

    def get_last(self, key: str) -> float:
        """Get last value of metric."""
        if key not in self.metrics or len(self.metrics[key]) == 0:
            return 0.0
        return self.metrics[key][-1]

    def reset(self):
        """Reset current metrics (save to history)."""
        for key, values in self.metrics.items():
            if len(values) > 0:
                self.history[key].append(self.get_avg(key))
        self.metrics = {key: [] for key in self.metrics.keys()}

    def get_all_avg(self) -> dict:
        """Get averages of all metrics."""
        return {key: self.get_avg(key) for key in self.metrics.keys()}

    def __repr__(self) -> str:
        """String representation."""
        metrics_str = ", ".join([f"{k}: {self.get_avg(k):.4f}" for k in self.metrics.keys()])
        return f"MetricLogger({metrics_str})"
