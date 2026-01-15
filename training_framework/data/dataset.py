"""Dataset classes for training."""

import json
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from .tokenizer import SimpleTokenizer


class Seq2SeqDataset(Dataset):
    """Sequence-to-sequence dataset for Transformer training."""

    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: SimpleTokenizer,
        max_length: int = 512,
        source_key: str = "source",
        target_key: str = "target",
    ):
        """
        Initialize dataset.

        Args:
            data_path: Path to data file (JSON Lines format).
            tokenizer: Tokenizer for encoding text.
            max_length: Maximum sequence length.
            source_key: Key for source text in JSON.
            target_key: Key for target text in JSON.
        """
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.source_key = source_key
        self.target_key = target_key

        # Load data
        self.data = self._load_data()

    def _load_data(self) -> List[Dict[str, str]]:
        """Load data from file."""
        data = []
        with open(self.data_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                if self.source_key in item and self.target_key in item:
                    data.append(item)

        print(f"Loaded {len(data)} examples from {self.data_path}")
        return data

    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get item by index.

        Returns:
            Dictionary with:
                - src: Source token IDs (max_length,)
                - tgt_input: Target input token IDs (max_length,)
                - tgt_output: Target output token IDs (max_length,)
                - src_length: Source sequence length
                - tgt_length: Target sequence length
        """
        item = self.data[idx]

        # Encode source
        src_ids = self.tokenizer.encode(
            item[self.source_key],
            add_bos=True,
            add_eos=True,
            max_length=self.max_length,
        )

        # Encode target
        tgt_ids = self.tokenizer.encode(
            item[self.target_key],
            add_bos=True,
            add_eos=True,
            max_length=self.max_length,
        )

        # Prepare target input and output
        # Target input: <bos> token1 token2 ... tokenN
        # Target output: token1 token2 ... tokenN <eos>
        tgt_input = tgt_ids[:-1] if len(tgt_ids) > 1 else tgt_ids
        tgt_output = tgt_ids[1:] if len(tgt_ids) > 1 else tgt_ids

        # Store original lengths
        src_length = len(src_ids)
        tgt_length = len(tgt_input)

        # Pad sequences
        src_ids = self._pad_sequence(src_ids, self.max_length, self.tokenizer.pad_token_id)
        tgt_input = self._pad_sequence(tgt_input, self.max_length, self.tokenizer.pad_token_id)
        tgt_output = self._pad_sequence(tgt_output, self.max_length, self.tokenizer.pad_token_id)

        return {
            'src': torch.tensor(src_ids, dtype=torch.long),
            'tgt_input': torch.tensor(tgt_input, dtype=torch.long),
            'tgt_output': torch.tensor(tgt_output, dtype=torch.long),
            'src_length': torch.tensor(src_length, dtype=torch.long),
            'tgt_length': torch.tensor(tgt_length, dtype=torch.long),
        }

    @staticmethod
    def _pad_sequence(seq: List[int], max_length: int, pad_id: int) -> List[int]:
        """Pad sequence to max_length."""
        if len(seq) >= max_length:
            return seq[:max_length]
        else:
            return seq + [pad_id] * (max_length - len(seq))


class TransformerDataset(Seq2SeqDataset):
    """Alias for Seq2SeqDataset."""
    pass


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for DataLoader.

    Args:
        batch: List of dataset items.

    Returns:
        Batched tensors.
    """
    src = torch.stack([item['src'] for item in batch])
    tgt_input = torch.stack([item['tgt_input'] for item in batch])
    tgt_output = torch.stack([item['tgt_output'] for item in batch])
    src_length = torch.stack([item['src_length'] for item in batch])
    tgt_length = torch.stack([item['tgt_length'] for item in batch])

    # Create padding masks (True where padding)
    src_padding_mask = (src == batch[0]['src'][0]).to(src.device)  # Assumes pad_id is first element
    tgt_padding_mask = (tgt_input == batch[0]['tgt_input'][0]).to(tgt_input.device)

    return {
        'src': src,
        'tgt_input': tgt_input,
        'tgt_output': tgt_output,
        'src_length': src_length,
        'tgt_length': tgt_length,
        'src_padding_mask': src_padding_mask,
        'tgt_padding_mask': tgt_padding_mask,
    }
