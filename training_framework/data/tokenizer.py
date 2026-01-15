"""Tokenizer for text data."""

import json
from pathlib import Path
from typing import List, Dict, Optional, Union
from collections import Counter


class SimpleTokenizer:
    """Simple word/character tokenizer with vocabulary."""

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        pad_token: str = "<pad>",
        unk_token: str = "<unk>",
        bos_token: str = "<bos>",
        eos_token: str = "<eos>",
        tokenize_mode: str = "word",  # word or char
    ):
        """
        Initialize tokenizer.

        Args:
            vocab: Vocabulary dictionary (token -> id).
            pad_token: Padding token.
            unk_token: Unknown token.
            bos_token: Beginning of sequence token.
            eos_token: End of sequence token.
            tokenize_mode: Tokenization mode ('word' or 'char').
        """
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.tokenize_mode = tokenize_mode

        # Initialize vocab with special tokens
        if vocab is None:
            self.vocab = {
                pad_token: 0,
                bos_token: 1,
                eos_token: 2,
                unk_token: 3,
            }
        else:
            self.vocab = vocab

        # Create reverse vocab
        self.id2token = {v: k for k, v in self.vocab.items()}

        # Special token IDs
        self.pad_token_id = self.vocab[pad_token]
        self.unk_token_id = self.vocab[unk_token]
        self.bos_token_id = self.vocab[bos_token]
        self.eos_token_id = self.vocab[eos_token]

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into tokens."""
        if self.tokenize_mode == "word":
            return text.strip().split()
        elif self.tokenize_mode == "char":
            return list(text.strip())
        else:
            raise ValueError(f"Unknown tokenize_mode: {self.tokenize_mode}")

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: Optional[int] = None,
    ) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text.
            add_bos: Whether to add BOS token.
            add_eos: Whether to add EOS token.
            max_length: Maximum sequence length (truncate if longer).

        Returns:
            List of token IDs.
        """
        tokens = self.tokenize(text)
        ids = [self.vocab.get(token, self.unk_token_id) for token in tokens]

        if add_bos:
            ids = [self.bos_token_id] + ids
        if add_eos:
            ids = ids + [self.eos_token_id]

        if max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]

        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs to text.

        Args:
            ids: List of token IDs.
            skip_special_tokens: Whether to skip special tokens.

        Returns:
            Decoded text.
        """
        special_ids = {self.pad_token_id, self.bos_token_id, self.eos_token_id}

        tokens = []
        for id in ids:
            if skip_special_tokens and id in special_ids:
                continue
            token = self.id2token.get(id, self.unk_token)
            tokens.append(token)

        if self.tokenize_mode == "word":
            return " ".join(tokens)
        else:  # char
            return "".join(tokens)

    def __len__(self) -> int:
        """Return vocabulary size."""
        return len(self.vocab)

    def save(self, path: Union[str, Path]):
        """Save vocabulary to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        vocab_data = {
            'vocab': self.vocab,
            'pad_token': self.pad_token,
            'unk_token': self.unk_token,
            'bos_token': self.bos_token,
            'eos_token': self.eos_token,
            'tokenize_mode': self.tokenize_mode,
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(vocab_data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> 'SimpleTokenizer':
        """Load vocabulary from JSON file."""
        path = Path(path)
        with open(path, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)

        return cls(
            vocab=vocab_data['vocab'],
            pad_token=vocab_data['pad_token'],
            unk_token=vocab_data['unk_token'],
            bos_token=vocab_data['bos_token'],
            eos_token=vocab_data['eos_token'],
            tokenize_mode=vocab_data['tokenize_mode'],
        )


def build_vocab_from_file(
    file_path: Union[str, Path],
    min_freq: int = 2,
    max_vocab_size: Optional[int] = None,
    tokenize_mode: str = "word",
    source_key: str = "source",
    target_key: str = "target",
) -> SimpleTokenizer:
    """
    Build vocabulary from data file (JSON Lines format).

    Args:
        file_path: Path to data file.
        min_freq: Minimum token frequency.
        max_vocab_size: Maximum vocabulary size.
        tokenize_mode: Tokenization mode.
        source_key: Key for source text in JSON.
        target_key: Key for target text in JSON.

    Returns:
        SimpleTokenizer with built vocabulary.

    Example data format (JSONL):
        {"source": "Hello world", "target": "你好世界"}
        {"source": "Good morning", "target": "早上好"}
    """
    counter = Counter()

    # Read file and count tokens
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())

            # Tokenize source
            if source_key in data:
                if tokenize_mode == "word":
                    tokens = data[source_key].strip().split()
                else:
                    tokens = list(data[source_key].strip())
                counter.update(tokens)

            # Tokenize target
            if target_key in data:
                if tokenize_mode == "word":
                    tokens = data[target_key].strip().split()
                else:
                    tokens = list(data[target_key].strip())
                counter.update(tokens)

    # Build vocabulary
    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
    }

    # Add tokens based on frequency
    sorted_tokens = sorted(counter.items(), key=lambda x: x[1], reverse=True)

    for token, freq in sorted_tokens:
        if freq < min_freq:
            break

        if max_vocab_size is not None and len(vocab) >= max_vocab_size:
            break

        if token not in vocab:
            vocab[token] = len(vocab)

    print(f"Built vocabulary with {len(vocab)} tokens (min_freq={min_freq})")

    return SimpleTokenizer(vocab=vocab, tokenize_mode=tokenize_mode)
