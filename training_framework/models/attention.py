"""Attention mechanisms for Transformer."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class ScaledDotProductAttention(nn.Module):
    """Scaled Dot-Product Attention."""

    def __init__(self, dropout: float = 0.1):
        """
        Initialize Scaled Dot-Product Attention.

        Args:
            dropout: Dropout probability.
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute scaled dot-product attention.

        Args:
            query: Query tensor (batch_size, n_heads, seq_len_q, d_k).
            key: Key tensor (batch_size, n_heads, seq_len_k, d_k).
            value: Value tensor (batch_size, n_heads, seq_len_v, d_v).
            mask: Attention mask (batch_size, 1, seq_len_q, seq_len_k) or (batch_size, n_heads, seq_len_q, seq_len_k).

        Returns:
            output: Attention output (batch_size, n_heads, seq_len_q, d_v).
            attention_weights: Attention weights (batch_size, n_heads, seq_len_q, seq_len_k).
        """
        d_k = query.size(-1)

        # Compute attention scores: (batch_size, n_heads, seq_len_q, seq_len_k)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)

        # Apply dropout
        attention_weights = self.dropout(attention_weights)

        # Compute weighted sum of values
        output = torch.matmul(attention_weights, value)

        return output, attention_weights


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        bias: bool = True,
    ):
        """
        Initialize Multi-Head Attention.

        Args:
            d_model: Model dimension.
            n_heads: Number of attention heads.
            dropout: Dropout probability.
            bias: Whether to use bias in linear projections.
        """
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.d_v = d_model // n_heads

        # Linear projections
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        self.w_o = nn.Linear(d_model, d_model, bias=bias)

        # Attention module
        self.attention = ScaledDotProductAttention(dropout=dropout)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Initialize weights
        self._reset_parameters()

    def _reset_parameters(self):
        """Initialize parameters using Xavier uniform."""
        nn.init.xavier_uniform_(self.w_q.weight)
        nn.init.xavier_uniform_(self.w_k.weight)
        nn.init.xavier_uniform_(self.w_v.weight)
        nn.init.xavier_uniform_(self.w_o.weight)

        if self.w_q.bias is not None:
            nn.init.zeros_(self.w_q.bias)
            nn.init.zeros_(self.w_k.bias)
            nn.init.zeros_(self.w_v.bias)
            nn.init.zeros_(self.w_o.bias)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> torch.Tensor:
        """
        Compute multi-head attention.

        Args:
            query: Query tensor (batch_size, seq_len_q, d_model).
            key: Key tensor (batch_size, seq_len_k, d_model).
            value: Value tensor (batch_size, seq_len_v, d_model).
            mask: Attention mask (batch_size, 1, seq_len_q, seq_len_k).
            return_attention: Whether to return attention weights.

        Returns:
            output: Attention output (batch_size, seq_len_q, d_model).
            attention_weights (optional): Attention weights if return_attention=True.
        """
        batch_size = query.size(0)

        # Linear projections and reshape to (batch_size, n_heads, seq_len, d_k)
        q = self.w_q(query).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(value).view(batch_size, -1, self.n_heads, self.d_v).transpose(1, 2)

        # Compute attention
        attn_output, attn_weights = self.attention(q, k, v, mask=mask)

        # Concatenate heads and apply output projection
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        output = self.w_o(attn_output)

        if return_attention:
            return output, attn_weights
        return output


class RelativePositionBias(nn.Module):
    """Relative position bias for attention (T5-style)."""

    def __init__(
        self,
        n_heads: int,
        num_buckets: int = 32,
        max_distance: int = 128,
        bidirectional: bool = True,
    ):
        """
        Initialize relative position bias.

        Args:
            n_heads: Number of attention heads.
            num_buckets: Number of relative position buckets.
            max_distance: Maximum distance.
            bidirectional: Whether to use bidirectional relative positions.
        """
        super().__init__()
        self.n_heads = n_heads
        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.bidirectional = bidirectional

        self.relative_attention_bias = nn.Embedding(num_buckets, n_heads)

    @staticmethod
    def _relative_position_bucket(
        relative_position: torch.Tensor,
        bidirectional: bool = True,
        num_buckets: int = 32,
        max_distance: int = 128,
    ) -> torch.Tensor:
        """
        Translate relative position to a bucket number.

        Args:
            relative_position: Relative position.
            bidirectional: Whether to use bidirectional relative positions.
            num_buckets: Number of buckets.
            max_distance: Maximum distance.

        Returns:
            Relative position bucket.
        """
        ret = 0
        n = -relative_position

        if bidirectional:
            num_buckets //= 2
            ret += (n < 0).long() * num_buckets
            n = torch.abs(n)
        else:
            n = torch.max(n, torch.zeros_like(n))

        # Half of the buckets are for exact increments in positions
        max_exact = num_buckets // 2
        is_small = n < max_exact

        # The other half of the buckets are for logarithmically bigger bins
        val_if_large = max_exact + (
            torch.log(n.float() / max_exact) / math.log(max_distance / max_exact) * (num_buckets - max_exact)
        ).long()
        val_if_large = torch.min(val_if_large, torch.full_like(val_if_large, num_buckets - 1))

        ret += torch.where(is_small, n, val_if_large)
        return ret

    def forward(self, seq_len_q: int, seq_len_k: int) -> torch.Tensor:
        """
        Compute relative position bias.

        Args:
            seq_len_q: Query sequence length.
            seq_len_k: Key sequence length.

        Returns:
            Relative position bias (1, n_heads, seq_len_q, seq_len_k).
        """
        # Compute relative positions
        q_pos = torch.arange(seq_len_q, dtype=torch.long, device=self.relative_attention_bias.weight.device)
        k_pos = torch.arange(seq_len_k, dtype=torch.long, device=self.relative_attention_bias.weight.device)

        relative_position = k_pos[None, :] - q_pos[:, None]

        # Get bucket
        rp_bucket = self._relative_position_bucket(
            relative_position,
            bidirectional=self.bidirectional,
            num_buckets=self.num_buckets,
            max_distance=self.max_distance,
        )

        # Get bias values
        values = self.relative_attention_bias(rp_bucket)  # (seq_len_q, seq_len_k, n_heads)
        values = values.permute(2, 0, 1).unsqueeze(0)  # (1, n_heads, seq_len_q, seq_len_k)

        return values
