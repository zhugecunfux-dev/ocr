"""Main training script."""

import sys
import os
import argparse
import random
import numpy as np
import torch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import load_config
from utils.logger import setup_logger
from utils.distributed import setup_distributed, cleanup_distributed, is_main_process
from models.transformer import Transformer
from data.tokenizer import SimpleTokenizer, build_vocab_from_file
from data.dataset import Seq2SeqDataset
from data.dataloader import create_dataloader
from training.trainer import Trainer


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Make cudnn deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train Transformer model")

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config file (YAML or JSON)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="Enable distributed training",
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=0,
        help="Local rank for distributed training",
    )
    # Config overrides
    parser.add_argument("--batch_size", type=int, help="Override batch size")
    parser.add_argument("--learning_rate", type=float, help="Override learning rate")
    parser.add_argument("--num_epochs", type=int, help="Override number of epochs")
    parser.add_argument("--device", type=str, help="Override device (cuda/cpu)")

    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()

    # Load config
    config = load_config(args.config)

    # Apply command-line overrides
    overrides = {}
    if args.batch_size is not None:
        overrides['training.batch_size'] = args.batch_size
    if args.learning_rate is not None:
        overrides['training.learning_rate'] = args.learning_rate
    if args.num_epochs is not None:
        overrides['training.num_epochs'] = args.num_epochs
    if args.device is not None:
        overrides['training.device'] = args.device

    if overrides:
        config.update(overrides)

    # Set seed
    set_seed(config.seed)

    # Setup distributed training
    distributed = args.distributed
    if distributed:
        setup_distributed(
            backend=config.distributed.backend,
            init_method=config.distributed.init_method,
        )

    # Setup logger
    logger = setup_logger(
        name="transformer_training",
        log_level=config.logging.log_level,
        log_dir=config.logging.log_dir if is_main_process() else None,
    )

    # Log config
    if is_main_process():
        logger.info("=" * 80)
        logger.info("Training Configuration:")
        logger.info("=" * 80)
        for key, value in config.to_dict().items():
            logger.info(f"  {key}: {value}")
        logger.info("=" * 80)

    # Determine device
    if config.training.device == "cuda" and torch.cuda.is_available():
        device = f"cuda:{torch.cuda.current_device()}" if distributed else "cuda"
    else:
        device = "cpu"
        logger.warning("CUDA not available, using CPU")

    logger.info(f"Using device: {device}")

    # Build or load vocabulary
    if config.data.build_vocab:
        logger.info("Building vocabulary from training data...")
        tokenizer = build_vocab_from_file(
            file_path=config.data.train_data,
            min_freq=config.data.min_freq,
            tokenize_mode=config.data.tokenizer_type,
        )

        # Save vocabulary
        if is_main_process():
            vocab_path = os.path.join(config.logging.checkpoint_dir, "vocab.json")
            tokenizer.save(vocab_path)
            logger.info(f"Saved vocabulary to {vocab_path}")
    else:
        logger.info(f"Loading vocabulary from {config.data.vocab_file}")
        tokenizer = SimpleTokenizer.load(config.data.vocab_file)

    # Update config with actual vocab size
    config.model.vocab_size = len(tokenizer)
    logger.info(f"Vocabulary size: {config.model.vocab_size}")

    # Create datasets
    logger.info("Loading datasets...")
    train_dataset = Seq2SeqDataset(
        data_path=config.data.train_data,
        tokenizer=tokenizer,
        max_length=config.data.max_seq_length,
    )

    val_dataset = None
    if config.data.val_data is not None:
        val_dataset = Seq2SeqDataset(
            data_path=config.data.val_data,
            tokenizer=tokenizer,
            max_length=config.data.max_seq_length,
        )

    # Create dataloaders
    logger.info("Creating dataloaders...")

    train_dataloader = create_dataloader(
        dataset=train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        distributed=distributed,
        seed=config.seed,
    )

    val_dataloader = None
    if val_dataset is not None:
        val_dataloader = create_dataloader(
            dataset=val_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            pin_memory=config.data.pin_memory,
            distributed=distributed,
            seed=config.seed,
        )

    # Create model
    logger.info("Creating model...")
    model = Transformer.from_config(config)

    num_params = model.get_num_params(non_embedding=False)
    num_params_non_embed = model.get_num_params(non_embedding=True)
    logger.info(f"Model parameters: {num_params:,} (non-embedding: {num_params_non_embed:,})")

    # Create trainer
    logger.info("Creating trainer...")
    trainer = Trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        device=device,
        distributed=distributed,
    )

    # Resume from checkpoint if specified
    if args.resume is not None:
        trainer.resume_from_checkpoint(args.resume)

    # Start training
    try:
        trainer.train()
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
    finally:
        # Cleanup
        if distributed:
            cleanup_distributed()

    logger.info("Training finished!")


if __name__ == "__main__":
    main()
