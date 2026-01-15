"""Configuration management for training framework."""

import yaml
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union
from dataclasses import dataclass, field, asdict


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    d_model: int = 512
    nhead: int = 8
    num_encoder_layers: int = 6
    num_decoder_layers: int = 6
    dim_feedforward: int = 2048
    dropout: float = 0.1
    activation: str = "relu"
    max_seq_length: int = 512
    vocab_size: int = 32000
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    use_positional_encoding: bool = True
    positional_encoding_type: str = "sinusoidal"  # sinusoidal or learned


@dataclass
class TrainingConfig:
    """Training configuration."""
    batch_size: int = 32
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    warmup_steps: int = 4000
    warmup_ratio: float = 0.1
    label_smoothing: float = 0.1

    # Device and precision
    device: str = "cuda"
    mixed_precision: bool = True
    compile_model: bool = False  # torch.compile for PyTorch 2.0+

    # Optimization
    optimizer: str = "adamw"  # adamw, adam, sgd
    scheduler: str = "cosine"  # cosine, linear, constant, plateau
    adam_beta1: float = 0.9
    adam_beta2: float = 0.98
    adam_epsilon: float = 1e-9

    # Regularization
    use_ema: bool = False  # Exponential Moving Average
    ema_decay: float = 0.9999

    # Early stopping
    early_stopping: bool = True
    early_stopping_patience: int = 10
    early_stopping_metric: str = "val_loss"
    early_stopping_mode: str = "min"  # min or max


@dataclass
class DataConfig:
    """Data configuration."""
    train_data: str = "data/train.jsonl"
    val_data: str = "data/val.jsonl"
    test_data: Optional[str] = None

    # Data processing
    max_seq_length: int = 512
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2

    # Tokenization
    tokenizer_type: str = "bpe"  # bpe, wordpiece, char
    vocab_file: Optional[str] = None
    build_vocab: bool = True
    min_freq: int = 2

    # Data augmentation
    use_augmentation: bool = False
    augmentation_prob: float = 0.1


@dataclass
class LoggingConfig:
    """Logging configuration."""
    log_dir: str = "logs"
    log_level: str = "INFO"
    log_interval: int = 100

    # TensorBoard
    use_tensorboard: bool = True
    tensorboard_dir: str = "runs"

    # Weights & Biases
    use_wandb: bool = False
    wandb_project: str = "transformer-training"
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_interval: int = 1000
    save_total_limit: int = 5
    save_best_only: bool = False
    metric_for_best: str = "val_loss"
    mode_for_best: str = "min"  # min or max


@dataclass
class DistributedConfig:
    """Distributed training configuration."""
    enabled: bool = False
    backend: str = "nccl"  # nccl, gloo, mpi
    init_method: str = "env://"
    world_size: int = 1
    rank: int = 0
    local_rank: int = 0
    find_unused_parameters: bool = False


@dataclass
class Config:
    """Main configuration class combining all configs."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)

    # Metadata
    experiment_name: str = "transformer_training"
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)

    def save(self, path: Union[str, Path]) -> None:
        """Save config to YAML file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create config from dictionary."""
        model_config = ModelConfig(**config_dict.get('model', {}))
        training_config = TrainingConfig(**config_dict.get('training', {}))
        data_config = DataConfig(**config_dict.get('data', {}))
        logging_config = LoggingConfig(**config_dict.get('logging', {}))
        distributed_config = DistributedConfig(**config_dict.get('distributed', {}))

        return cls(
            model=model_config,
            training=training_config,
            data=data_config,
            logging=logging_config,
            distributed=distributed_config,
            experiment_name=config_dict.get('experiment_name', 'transformer_training'),
            seed=config_dict.get('seed', 42),
        )

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> 'Config':
        """Load config from YAML file."""
        path = Path(path)
        with open(path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> 'Config':
        """Load config from JSON file."""
        path = Path(path)
        with open(path, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    def update(self, updates: Dict[str, Any]) -> None:
        """Update config with dictionary of updates."""
        for key, value in updates.items():
            if '.' in key:
                # Handle nested updates like "model.d_model"
                parts = key.split('.')
                obj = self
                for part in parts[:-1]:
                    obj = getattr(obj, part)
                setattr(obj, parts[-1], value)
            else:
                setattr(self, key, value)

    def __repr__(self) -> str:
        """Pretty print config."""
        import pprint
        return pprint.pformat(self.to_dict())


def load_config(path: Optional[Union[str, Path]] = None,
                overrides: Optional[Dict[str, Any]] = None) -> Config:
    """
    Load configuration from file with optional overrides.

    Args:
        path: Path to config file (YAML or JSON). If None, use default config.
        overrides: Dictionary of config overrides.

    Returns:
        Config object.

    Example:
        >>> config = load_config('configs/default.yaml', {'training.batch_size': 64})
    """
    if path is None:
        config = Config()
    else:
        path = Path(path)
        if path.suffix in ['.yaml', '.yml']:
            config = Config.from_yaml(path)
        elif path.suffix == '.json':
            config = Config.from_json(path)
        else:
            raise ValueError(f"Unsupported config file format: {path.suffix}")

    if overrides:
        config.update(overrides)

    return config


def merge_configs(base_config: Config, override_config: Dict[str, Any]) -> Config:
    """
    Merge base config with override config.

    Args:
        base_config: Base configuration.
        override_config: Override configuration dictionary.

    Returns:
        Merged config.
    """
    merged = Config.from_dict(base_config.to_dict())
    merged.update(override_config)
    return merged
