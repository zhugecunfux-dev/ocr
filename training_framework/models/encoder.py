"""Transformer Encoder."""

import torch
import torch.nn as nn
from typing import Optional
from .attention import MultiHeadAttention


class TransformerEncoderLayer(nn.Module):
    """Transformer Encoder Layer."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: str = "relu",
        layer_norm_eps: float = 1e-5,
        norm_first: bool = False,
    ):
        """
        Initialize Transformer Encoder Layer.

        Args:
            d_model: Model dimension.
            n_heads: Number of attention heads.
            dim_feedforward: Dimension of feedforward network.
            dropout: Dropout probability.
            activation: Activation function ('relu' or 'gelu').
            layer_norm_eps: Layer normalization epsilon.
            norm_first: Whether to apply layer norm before attention/feedforward (pre-norm).
        """
        super().__init__()

        self.d_model = d_model
        self.norm_first = norm_first

        # Multi-head self-attention
        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )

        # Feedforward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU() if activation == "relu" else nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)

        # Dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through encoder layer.

        Args:
            src: Source tensor (batch_size, seq_len, d_model).
            src_mask: Source attention mask (batch_size, seq_len, seq_len).
            src_key_padding_mask: Source padding mask (batch_size, seq_len).

        Returns:
            Output tensor (batch_size, seq_len, d_model).
        """
        # Prepare attention mask
        attn_mask = None
        if src_mask is not None or src_key_padding_mask is not None:
            attn_mask = self._prepare_mask(src_mask, src_key_padding_mask, src.size(1))

        if self.norm_first:
            # Pre-norm architecture
            # Self-attention
            src2 = self.norm1(src)
            src2 = self.self_attn(src2, src2, src2, mask=attn_mask)
            src = src + self.dropout1(src2)

            # Feedforward
            src2 = self.norm2(src)
            src2 = self.ffn(src2)
            src = src + self.dropout2(src2)
        else:
            # Post-norm architecture (original Transformer)
            # Self-attention
            src2 = self.self_attn(src, src, src, mask=attn_mask)
            src = src + self.dropout1(src2)
            src = self.norm1(src)

            # Feedforward
            src2 = self.ffn(src)
            src = src + self.dropout2(src2)
            src = self.norm2(src)

        return src

    def _prepare_mask(
        self,
        attn_mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
        seq_len: int,
    ) -> Optional[torch.Tensor]:
        """
        Prepare attention mask.

        Args:
            attn_mask: Attention mask.
            key_padding_mask: Key padding mask.
            seq_len: Sequence length.

        Returns:
            Combined mask.
        """
        if attn_mask is not None and key_padding_mask is not None:
            # Combine masks
            combined_mask = attn_mask.clone()
            if key_padding_mask.dim() == 2:
                # Expand key_padding_mask: (batch_size, seq_len) -> (batch_size, 1, 1, seq_len)
                key_padding_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            combined_mask = combined_mask & key_padding_mask
            return combined_mask
        elif key_padding_mask is not None:
            if key_padding_mask.dim() == 2:
                # (batch_size, seq_len) -> (batch_size, 1, 1, seq_len)
                return key_padding_mask.unsqueeze(1).unsqueeze(2)
            return key_padding_mask
        else:
            return attn_mask


class TransformerEncoder(nn.Module):
    """Transformer Encoder."""

    def __init__(
        self,
        encoder_layer: TransformerEncoderLayer,
        num_layers: int,
        norm: Optional[nn.Module] = None,
    ):
        """
        Initialize Transformer Encoder.

        Args:
            encoder_layer: Encoder layer module.
            num_layers: Number of encoder layers.
            norm: Final layer normalization (optional).
        """
        super().__init__()

        self.layers = nn.ModuleList([
            self._get_clones(encoder_layer, num_layers)
        ])
        self.num_layers = num_layers
        self.norm = norm

    @staticmethod
    def _get_clones(module: nn.Module, n: int) -> nn.ModuleList:
        """Clone module n times."""
        import copy
        return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through encoder.

        Args:
            src: Source tensor (batch_size, seq_len, d_model).
            src_mask: Source attention mask.
            src_key_padding_mask: Source padding mask.

        Returns:
            Encoded output (batch_size, seq_len, d_model).
        """
        output = src

        for layer in self.layers[0]:
            output = layer(output, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask)

        if self.norm is not None:
            output = self.norm(output)

        return output

    @classmethod
    def from_config(
        cls,
        d_model: int,
        n_heads: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: str = "relu",
        norm_first: bool = False,
        layer_norm_eps: float = 1e-5,
    ) -> 'TransformerEncoder':
        """
        Create encoder from configuration.

        Args:
            d_model: Model dimension.
            n_heads: Number of attention heads.
            num_layers: Number of encoder layers.
            dim_feedforward: Dimension of feedforward network.
            dropout: Dropout probability.
            activation: Activation function.
            norm_first: Whether to use pre-norm architecture.
            layer_norm_eps: Layer normalization epsilon.

        Returns:
            TransformerEncoder instance.
        """
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            layer_norm_eps=layer_norm_eps,
            norm_first=norm_first,
        )

        norm = nn.LayerNorm(d_model, eps=layer_norm_eps) if norm_first else None

        return cls(encoder_layer, num_layers, norm)
