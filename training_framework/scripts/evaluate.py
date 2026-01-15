"""Evaluation script for trained model."""

import sys
import os
import argparse
import torch
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import load_config
from utils.logger import setup_logger
from utils.metrics import compute_metrics, accuracy, perplexity
from models.transformer import Transformer
from data.tokenizer import SimpleTokenizer
from data.dataset import Seq2SeqDataset
from data.dataloader import create_dataloader


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate Transformer model")

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config file",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to evaluation data (overrides config)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for evaluation",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda/cpu)",
    )
    parser.add_argument(
        "--compute_bleu",
        action="store_true",
        help="Compute BLEU score",
    )

    return parser.parse_args()


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: str,
    pad_token_id: int,
    compute_bleu: bool = False,
):
    """
    Evaluate model on dataset.

    Args:
        model: Model to evaluate.
        dataloader: Data loader.
        criterion: Loss criterion.
        device: Device to use.
        pad_token_id: Padding token ID.
        compute_bleu: Whether to compute BLEU score.

    Returns:
        Dictionary of evaluation metrics.
    """
    model.eval()

    total_loss = 0.0
    total_accuracy = 0.0
    total_samples = 0

    all_predictions = []
    all_targets = []

    for batch in tqdm(dataloader, desc="Evaluating"):
        # Move batch to device
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()}

        # Forward pass
        logits = model(
            src=batch['src'],
            tgt=batch['tgt_input'],
            src_key_padding_mask=(batch['src'] == pad_token_id),
            tgt_key_padding_mask=(batch['tgt_input'] == pad_token_id),
        )

        # Compute loss
        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            batch['tgt_output'].reshape(-1),
        )

        # Compute accuracy
        acc = accuracy(logits, batch['tgt_output'], ignore_index=pad_token_id)

        # Update totals
        batch_size = batch['src'].size(0)
        total_loss += loss.item() * batch_size
        total_accuracy += acc * batch_size
        total_samples += batch_size

        # Collect predictions for BLEU
        if compute_bleu:
            pred_tokens = logits.argmax(dim=-1)
            all_predictions.extend(pred_tokens.cpu().tolist())
            all_targets.extend(batch['tgt_output'].cpu().tolist())

    # Compute average metrics
    avg_loss = total_loss / total_samples
    avg_accuracy = total_accuracy / total_samples
    ppl = perplexity(avg_loss)

    metrics = {
        'loss': avg_loss,
        'accuracy': avg_accuracy,
        'perplexity': ppl,
    }

    # Compute BLEU if requested
    if compute_bleu:
        from utils.metrics import bleu_score
        bleu = bleu_score(all_predictions, all_targets)
        metrics['bleu'] = bleu

    return metrics


def main():
    """Main evaluation function."""
    args = parse_args()

    # Load config
    config = load_config(args.config)

    # Setup logger
    logger = setup_logger(
        name="transformer_eval",
        log_level="INFO",
    )

    # Determine device
    if args.device == "cuda" and torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
        logger.warning("CUDA not available, using CPU")

    logger.info(f"Using device: {device}")

    # Load tokenizer
    vocab_path = os.path.join(os.path.dirname(args.checkpoint), "vocab.json")
    if not os.path.exists(vocab_path):
        vocab_path = os.path.join(config.logging.checkpoint_dir, "vocab.json")

    logger.info(f"Loading vocabulary from {vocab_path}")
    tokenizer = SimpleTokenizer.load(vocab_path)
    logger.info(f"Vocabulary size: {len(tokenizer)}")

    # Update config
    config.model.vocab_size = len(tokenizer)

    # Load evaluation data
    eval_data_path = args.data if args.data is not None else config.data.val_data
    if eval_data_path is None:
        raise ValueError("No evaluation data specified")

    logger.info(f"Loading evaluation data from {eval_data_path}")
    eval_dataset = Seq2SeqDataset(
        data_path=eval_data_path,
        tokenizer=tokenizer,
        max_length=config.data.max_seq_length,
    )

    eval_dataloader = create_dataloader(
        dataset=eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=False,
        distributed=False,
    )

    # Create model
    logger.info("Creating model...")
    model = Transformer.from_config(config)
    model = model.to(device)

    # Load checkpoint
    logger.info(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    logger.info(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    logger.info(f"Checkpoint step: {checkpoint.get('step', 'unknown')}")

    # Create criterion
    criterion = torch.nn.CrossEntropyLoss(
        ignore_index=config.model.pad_token_id,
    )

    # Evaluate
    logger.info("Starting evaluation...")
    metrics = evaluate(
        model=model,
        dataloader=eval_dataloader,
        criterion=criterion,
        device=device,
        pad_token_id=config.model.pad_token_id,
        compute_bleu=args.compute_bleu,
    )

    # Print results
    logger.info("=" * 80)
    logger.info("Evaluation Results:")
    logger.info("=" * 80)
    for key, value in metrics.items():
        logger.info(f"  {key}: {value:.4f}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
