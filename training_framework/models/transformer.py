"""Complete Transformer model."""

import torch
import torch.nn as nn
import math
from typing import Optional, Tuple
from .encoder import TransformerEncoder, TransformerEncoderLayer
from .decoder import TransformerDecoder, TransformerDecoderLayer


class PositionalEncoding(nn.Module):
    """Positional Encoding for Transformer."""

    def __init__(
        self,
        d_model: int,
        max_len: int = 5000,
        dropout: float = 0.1,
        learnable: bool = False,
    ):
        """
        Initialize positional encoding.

        Args:
            d_model: Model dimension.
            max_len: Maximum sequence length.
            dropout: Dropout probability.
            learnable: Whether to use learnable positional embeddings.
        """
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model
        self.learnable = learnable

        if learnable:
            # Learnable positional embeddings
            self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model))
        else:
            # Sinusoidal positional encoding
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)

            pe = pe.unsqueeze(0)  # (1, max_len, d_model)
            self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.

        Args:
            x: Input tensor (batch_size, seq_len, d_model).

        Returns:
            Tensor with positional encoding added (batch_size, seq_len, d_model).
        """
        seq_len = x.size(1)

        if self.learnable:
            x = x + self.pos_embedding[:, :seq_len, :]
        else:
            x = x + self.pe[:, :seq_len, :]

        return self.dropout(x)


class Transformer(nn.Module):
    """
    Complete Transformer model for sequence-to-sequence tasks.

    Implements the architecture from "Attention Is All You Need" (Vaswani et al., 2017).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        n_heads: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        max_seq_length: int = 512,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_embeddings: bool = True,
        norm_first: bool = False,
        use_positional_encoding: bool = True,
        learnable_pos_encoding: bool = False,
    ):
        """
        Initialize Transformer model.

        Args:
            vocab_size: Vocabulary size.
            d_model: Model dimension.
            n_heads: Number of attention heads.
            num_encoder_layers: Number of encoder layers.
            num_decoder_layers: Number of decoder layers.
            dim_feedforward: Dimension of feedforward network.
            dropout: Dropout probability.
            activation: Activation function ('relu' or 'gelu').
            max_seq_length: Maximum sequence length.
            pad_token_id: Padding token ID.
            bos_token_id: Beginning of sequence token ID.
            eos_token_id: End of sequence token ID.
            tie_embeddings: Whether to tie input and output embeddings.
            norm_first: Whether to use pre-norm architecture.
            use_positional_encoding: Whether to use positional encoding.
            learnable_pos_encoding: Whether to use learnable positional embeddings.
        """
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.max_seq_length = max_seq_length

        # Embeddings
        self.src_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.tgt_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)

        # Positional encoding
        self.use_positional_encoding = use_positional_encoding
        if use_positional_encoding:
            self.pos_encoder = PositionalEncoding(
                d_model, max_seq_length, dropout, learnable=learnable_pos_encoding
            )

        # Encoder
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
        )
        encoder_norm = nn.LayerNorm(d_model) if norm_first else None
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        # Decoder
        decoder_layer = TransformerDecoderLayer(
            d_model=d_model,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            norm_first=norm_first,
        )
        decoder_norm = nn.LayerNorm(d_model) if norm_first else None
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm)

        # Output projection
        self.output_projection = nn.Linear(d_model, vocab_size)

        # Tie embeddings
        if tie_embeddings:
            self.output_projection.weight = self.tgt_embedding.weight

        # Initialize parameters
        self._reset_parameters()

    def _reset_parameters(self):
        """Initialize parameters."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            src: Source sequence (batch_size, src_len).
            tgt: Target sequence (batch_size, tgt_len).
            src_mask: Source attention mask.
            tgt_mask: Target attention mask (causal mask).
            src_key_padding_mask: Source padding mask.
            tgt_key_padding_mask: Target padding mask.

        Returns:
            Output logits (batch_size, tgt_len, vocab_size).
        """
        # Embed and encode source
        src_embedded = self.src_embedding(src) * math.sqrt(self.d_model)
        if self.use_positional_encoding:
            src_embedded = self.pos_encoder(src_embedded)

        memory = self.encoder(
            src_embedded,
            src_mask=src_mask,
            src_key_padding_mask=src_key_padding_mask,
        )

        # Embed and decode target
        tgt_embedded = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        if self.use_positional_encoding:
            tgt_embedded = self.pos_encoder(tgt_embedded)

        # Generate causal mask if not provided
        if tgt_mask is None:
            tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(tgt.device)

        output = self.decoder(
            tgt_embedded,
            memory,
            tgt_mask=tgt_mask,
            memory_mask=None,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )

        # Project to vocabulary
        logits = self.output_projection(output)

        return logits

    def encode(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode source sequence.

        Args:
            src: Source sequence (batch_size, src_len).
            src_mask: Source attention mask.
            src_key_padding_mask: Source padding mask.

        Returns:
            Encoded memory (batch_size, src_len, d_model).
        """
        src_embedded = self.src_embedding(src) * math.sqrt(self.d_model)
        if self.use_positional_encoding:
            src_embedded = self.pos_encoder(src_embedded)

        memory = self.encoder(
            src_embedded,
            src_mask=src_mask,
            src_key_padding_mask=src_key_padding_mask,
        )

        return memory

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Decode target sequence.

        Args:
            tgt: Target sequence (batch_size, tgt_len).
            memory: Encoded source (batch_size, src_len, d_model).
            tgt_mask: Target attention mask.
            tgt_key_padding_mask: Target padding mask.
            memory_key_padding_mask: Memory padding mask.

        Returns:
            Output logits (batch_size, tgt_len, vocab_size).
        """
        tgt_embedded = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        if self.use_positional_encoding:
            tgt_embedded = self.pos_encoder(tgt_embedded)

        if tgt_mask is None:
            tgt_mask = self.generate_square_subsequent_mask(tgt.size(1)).to(tgt.device)

        output = self.decoder(
            tgt_embedded,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )

        logits = self.output_projection(output)

        return logits

    @staticmethod
    def generate_square_subsequent_mask(sz: int) -> torch.Tensor:
        """
        Generate causal mask for decoder.

        Args:
            sz: Sequence length.

        Returns:
            Causal mask (sz, sz).
        """
        mask = torch.triu(torch.ones(sz, sz), diagonal=1).bool()
        mask = ~mask  # Invert: True where attention is allowed
        return mask.unsqueeze(0).unsqueeze(0)  # (1, 1, sz, sz)

    def get_num_params(self, non_embedding: bool = True) -> int:
        """
        Get number of parameters.

        Args:
            non_embedding: Whether to exclude embedding parameters.

        Returns:
            Number of parameters.
        """
        n_params = sum(p.numel() for p in self.parameters())

        if non_embedding:
            n_params -= self.src_embedding.weight.numel()
            n_params -= self.tgt_embedding.weight.numel()

        return n_params

    @classmethod
    def from_config(cls, config) -> 'Transformer':
        """
        Create model from configuration.

        Args:
            config: Configuration object with model settings.

        Returns:
            Transformer instance.
        """
        return cls(
            vocab_size=config.model.vocab_size,
            d_model=config.model.d_model,
            n_heads=config.model.nhead,
            num_encoder_layers=config.model.num_encoder_layers,
            num_decoder_layers=config.model.num_decoder_layers,
            dim_feedforward=config.model.dim_feedforward,
            dropout=config.model.dropout,
            activation=config.model.activation,
            max_seq_length=config.model.max_seq_length,
            pad_token_id=config.model.pad_token_id,
            bos_token_id=config.model.bos_token_id,
            eos_token_id=config.model.eos_token_id,
            use_positional_encoding=config.model.use_positional_encoding,
            learnable_pos_encoding=config.model.positional_encoding_type == "learned",
        )
