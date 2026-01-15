"""Transformer Decoder."""

import torch
import torch.nn as nn
from typing import Optional
from .attention import MultiHeadAttention


class TransformerDecoderLayer(nn.Module):
    """Transformer Decoder Layer."""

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
        Initialize Transformer Decoder Layer.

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

        # Multi-head self-attention (masked)
        self.self_attn = MultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )

        # Multi-head cross-attention
        self.cross_attn = MultiHeadAttention(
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
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps)

        # Dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through decoder layer.

        Args:
            tgt: Target tensor (batch_size, tgt_len, d_model).
            memory: Encoder output (batch_size, src_len, d_model).
            tgt_mask: Target attention mask (causal mask).
            memory_mask: Memory attention mask.
            tgt_key_padding_mask: Target padding mask.
            memory_key_padding_mask: Memory padding mask.

        Returns:
            Output tensor (batch_size, tgt_len, d_model).
        """
        # Prepare attention masks
        self_attn_mask = None
        if tgt_mask is not None or tgt_key_padding_mask is not None:
            self_attn_mask = self._prepare_mask(tgt_mask, tgt_key_padding_mask, tgt.size(1))

        cross_attn_mask = None
        if memory_mask is not None or memory_key_padding_mask is not None:
            cross_attn_mask = self._prepare_cross_mask(
                memory_mask, memory_key_padding_mask, tgt.size(1), memory.size(1)
            )

        if self.norm_first:
            # Pre-norm architecture
            # Self-attention
            tgt2 = self.norm1(tgt)
            tgt2 = self.self_attn(tgt2, tgt2, tgt2, mask=self_attn_mask)
            tgt = tgt + self.dropout1(tgt2)

            # Cross-attention
            tgt2 = self.norm2(tgt)
            tgt2 = self.cross_attn(tgt2, memory, memory, mask=cross_attn_mask)
            tgt = tgt + self.dropout2(tgt2)

            # Feedforward
            tgt2 = self.norm3(tgt)
            tgt2 = self.ffn(tgt2)
            tgt = tgt + self.dropout3(tgt2)
        else:
            # Post-norm architecture (original Transformer)
            # Self-attention
            tgt2 = self.self_attn(tgt, tgt, tgt, mask=self_attn_mask)
            tgt = tgt + self.dropout1(tgt2)
            tgt = self.norm1(tgt)

            # Cross-attention
            tgt2 = self.cross_attn(tgt, memory, memory, mask=cross_attn_mask)
            tgt = tgt + self.dropout2(tgt2)
            tgt = self.norm2(tgt)

            # Feedforward
            tgt2 = self.ffn(tgt)
            tgt = tgt + self.dropout3(tgt2)
            tgt = self.norm3(tgt)

        return tgt

    def _prepare_mask(
        self,
        attn_mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
        seq_len: int,
    ) -> Optional[torch.Tensor]:
        """Prepare self-attention mask."""
        if attn_mask is not None and key_padding_mask is not None:
            combined_mask = attn_mask.clone()
            if key_padding_mask.dim() == 2:
                key_padding_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            combined_mask = combined_mask & key_padding_mask
            return combined_mask
        elif key_padding_mask is not None:
            if key_padding_mask.dim() == 2:
                return key_padding_mask.unsqueeze(1).unsqueeze(2)
            return key_padding_mask
        else:
            return attn_mask

    def _prepare_cross_mask(
        self,
        attn_mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
        tgt_len: int,
        src_len: int,
    ) -> Optional[torch.Tensor]:
        """Prepare cross-attention mask."""
        if attn_mask is not None and key_padding_mask is not None:
            combined_mask = attn_mask.clone()
            if key_padding_mask.dim() == 2:
                # (batch_size, src_len) -> (batch_size, 1, tgt_len, src_len)
                key_padding_mask = key_padding_mask.unsqueeze(1).unsqueeze(1).expand(-1, -1, tgt_len, -1)
            combined_mask = combined_mask & key_padding_mask
            return combined_mask
        elif key_padding_mask is not None:
            if key_padding_mask.dim() == 2:
                return key_padding_mask.unsqueeze(1).unsqueeze(1).expand(-1, -1, tgt_len, -1)
            return key_padding_mask
        else:
            return attn_mask


class TransformerDecoder(nn.Module):
    """Transformer Decoder."""

    def __init__(
        self,
        decoder_layer: TransformerDecoderLayer,
        num_layers: int,
        norm: Optional[nn.Module] = None,
    ):
        """
        Initialize Transformer Decoder.

        Args:
            decoder_layer: Decoder layer module.
            num_layers: Number of decoder layers.
            norm: Final layer normalization (optional).
        """
        super().__init__()

        self.layers = nn.ModuleList([
            self._get_clones(decoder_layer, num_layers)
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
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through decoder.

        Args:
            tgt: Target tensor (batch_size, tgt_len, d_model).
            memory: Encoder output (batch_size, src_len, d_model).
            tgt_mask: Target attention mask (causal mask).
            memory_mask: Memory attention mask.
            tgt_key_padding_mask: Target padding mask.
            memory_key_padding_mask: Memory padding mask.

        Returns:
            Decoded output (batch_size, tgt_len, d_model).
        """
        output = tgt

        for layer in self.layers[0]:
            output = layer(
                output,
                memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )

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
    ) -> 'TransformerDecoder':
        """
        Create decoder from configuration.

        Args:
            d_model: Model dimension.
            n_heads: Number of attention heads.
            num_layers: Number of decoder layers.
            dim_feedforward: Dimension of feedforward network.
            dropout: Dropout probability.
            activation: Activation function.
            norm_first: Whether to use pre-norm architecture.
            layer_norm_eps: Layer normalization epsilon.

        Returns:
            TransformerDecoder instance.
        """
        decoder_layer = TransformerDecoderLayer(
            d_model=d_model,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            layer_norm_eps=layer_norm_eps,
            norm_first=norm_first,
        )

        norm = nn.LayerNorm(d_model, eps=layer_norm_eps) if norm_first else None

        return cls(decoder_layer, num_layers, norm)
