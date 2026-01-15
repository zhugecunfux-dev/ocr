"""Metrics for model evaluation."""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import numpy as np


def accuracy(predictions: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100) -> float:
    """
    Compute accuracy.

    Args:
        predictions: Model predictions (batch_size, seq_len, vocab_size) or (batch_size, vocab_size).
        targets: Ground truth labels (batch_size, seq_len) or (batch_size,).
        ignore_index: Index to ignore in accuracy calculation.

    Returns:
        Accuracy as float.
    """
    if predictions.dim() == 3:
        predictions = predictions.argmax(dim=-1)
    elif predictions.dim() == 2:
        predictions = predictions.argmax(dim=-1)

    mask = targets != ignore_index
    correct = (predictions == targets) & mask
    accuracy = correct.sum().item() / mask.sum().item() if mask.sum() > 0 else 0.0

    return accuracy


def perplexity(loss: float) -> float:
    """
    Compute perplexity from loss.

    Args:
        loss: Cross-entropy loss.

    Returns:
        Perplexity.
    """
    return np.exp(loss)


def bleu_score(predictions: List[List[int]],
               references: List[List[int]],
               max_n: int = 4) -> float:
    """
    Compute BLEU score (simplified version).

    Args:
        predictions: List of predicted sequences.
        references: List of reference sequences.
        max_n: Maximum n-gram order.

    Returns:
        BLEU score.

    Note:
        This is a simplified implementation. For production, use sacrebleu library.
    """
    from collections import Counter
    import math

    def get_ngrams(sequence: List[int], n: int) -> Counter:
        """Extract n-grams from sequence."""
        ngrams = []
        for i in range(len(sequence) - n + 1):
            ngrams.append(tuple(sequence[i:i+n]))
        return Counter(ngrams)

    # Compute precision for each n-gram order
    precisions = []
    for n in range(1, max_n + 1):
        pred_ngrams_total = 0
        ref_ngrams_total = 0
        clipped_count = 0

        for pred, ref in zip(predictions, references):
            pred_ngrams = get_ngrams(pred, n)
            ref_ngrams = get_ngrams(ref, n)

            pred_ngrams_total += sum(pred_ngrams.values())

            for ngram, count in pred_ngrams.items():
                clipped_count += min(count, ref_ngrams.get(ngram, 0))

        if pred_ngrams_total == 0:
            precision = 0.0
        else:
            precision = clipped_count / pred_ngrams_total

        precisions.append(precision)

    # Compute brevity penalty
    pred_len = sum(len(pred) for pred in predictions)
    ref_len = sum(len(ref) for ref in references)

    if pred_len > ref_len:
        bp = 1.0
    else:
        bp = math.exp(1 - ref_len / pred_len) if pred_len > 0 else 0.0

    # Compute BLEU score
    if min(precisions) > 0:
        log_precisions = [math.log(p) for p in precisions]
        geo_mean = math.exp(sum(log_precisions) / len(log_precisions))
        bleu = bp * geo_mean
    else:
        bleu = 0.0

    return bleu


def rouge_l(predictions: List[List[int]], references: List[List[int]]) -> float:
    """
    Compute ROUGE-L score (simplified version).

    Args:
        predictions: List of predicted sequences.
        references: List of reference sequences.

    Returns:
        ROUGE-L F1 score.

    Note:
        This is a simplified implementation. For production, use rouge-score library.
    """
    def lcs_length(x: List[int], y: List[int]) -> int:
        """Compute longest common subsequence length."""
        m, n = len(x), len(y)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if x[i-1] == y[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])

        return dp[m][n]

    total_f1 = 0.0
    for pred, ref in zip(predictions, references):
        lcs_len = lcs_length(pred, ref)

        if len(pred) == 0 or len(ref) == 0:
            f1 = 0.0
        else:
            precision = lcs_len / len(pred) if len(pred) > 0 else 0.0
            recall = lcs_len / len(ref) if len(ref) > 0 else 0.0

            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0.0

        total_f1 += f1

    return total_f1 / len(predictions) if predictions else 0.0


def top_k_accuracy(predictions: torch.Tensor,
                   targets: torch.Tensor,
                   k: int = 5,
                   ignore_index: int = -100) -> float:
    """
    Compute top-k accuracy.

    Args:
        predictions: Model predictions (batch_size, vocab_size) or (batch_size, seq_len, vocab_size).
        targets: Ground truth labels (batch_size,) or (batch_size, seq_len).
        k: Top-k value.
        ignore_index: Index to ignore.

    Returns:
        Top-k accuracy.
    """
    if predictions.dim() == 3:
        batch_size, seq_len, vocab_size = predictions.shape
        predictions = predictions.reshape(-1, vocab_size)
        targets = targets.reshape(-1)

    mask = targets != ignore_index
    targets = targets[mask]
    predictions = predictions[mask]

    if len(targets) == 0:
        return 0.0

    _, top_k_preds = predictions.topk(k, dim=1)
    correct = top_k_preds.eq(targets.unsqueeze(1)).any(dim=1)
    accuracy = correct.float().mean().item()

    return accuracy


def compute_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    loss: Optional[float] = None,
    ignore_index: int = -100,
    compute_bleu: bool = False,
    compute_rouge: bool = False,
) -> Dict[str, float]:
    """
    Compute multiple metrics.

    Args:
        predictions: Model predictions.
        targets: Ground truth labels.
        loss: Loss value.
        ignore_index: Index to ignore.
        compute_bleu: Whether to compute BLEU score.
        compute_rouge: Whether to compute ROUGE score.

    Returns:
        Dictionary of metrics.
    """
    metrics = {}

    # Accuracy
    metrics['accuracy'] = accuracy(predictions, targets, ignore_index)

    # Top-5 accuracy
    if predictions.size(-1) >= 5:
        metrics['top5_accuracy'] = top_k_accuracy(predictions, targets, k=5, ignore_index=ignore_index)

    # Perplexity
    if loss is not None:
        metrics['perplexity'] = perplexity(loss)

    # BLEU and ROUGE (requires converting to token sequences)
    if compute_bleu or compute_rouge:
        if predictions.dim() == 3:
            pred_tokens = predictions.argmax(dim=-1)
        else:
            pred_tokens = predictions

        # Convert to lists (remove padding and special tokens)
        pred_list = []
        ref_list = []

        for i in range(len(pred_tokens)):
            pred_seq = pred_tokens[i].tolist()
            ref_seq = targets[i].tolist()

            # Remove ignore_index
            pred_seq = [t for t in pred_seq if t != ignore_index]
            ref_seq = [t for t in ref_seq if t != ignore_index]

            pred_list.append(pred_seq)
            ref_list.append(ref_seq)

        if compute_bleu:
            metrics['bleu'] = bleu_score(pred_list, ref_list)

        if compute_rouge:
            metrics['rouge_l'] = rouge_l(pred_list, ref_list)

    return metrics


class MetricsTracker:
    """Track metrics over time."""

    def __init__(self):
        """Initialize metrics tracker."""
        self.metrics = {}
        self.counts = {}

    def update(self, **kwargs):
        """Update metrics."""
        for key, value in kwargs.items():
            if key not in self.metrics:
                self.metrics[key] = 0.0
                self.counts[key] = 0

            self.metrics[key] += value
            self.counts[key] += 1

    def get_average(self, key: str) -> float:
        """Get average of a metric."""
        if key not in self.metrics or self.counts[key] == 0:
            return 0.0
        return self.metrics[key] / self.counts[key]

    def get_all_averages(self) -> Dict[str, float]:
        """Get all average metrics."""
        return {key: self.get_average(key) for key in self.metrics.keys()}

    def reset(self):
        """Reset all metrics."""
        self.metrics = {}
        self.counts = {}

    def __repr__(self) -> str:
        """String representation."""
        avgs = self.get_all_averages()
        metrics_str = ", ".join([f"{k}: {v:.4f}" for k, v in avgs.items()])
        return f"MetricsTracker({metrics_str})"
