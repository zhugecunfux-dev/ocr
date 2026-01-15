"""Inference script for text generation."""

import sys
import os
import argparse
import torch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import load_config
from models.transformer import Transformer
from data.tokenizer import SimpleTokenizer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run inference with Transformer model")

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config file (optional, can infer from checkpoint dir)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input text for translation/generation",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=None,
        help="Input file with one sentence per line",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Output file for results",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=100,
        help="Maximum generation length",
    )
    parser.add_argument(
        "--beam_size",
        type=int,
        default=1,
        help="Beam size for beam search (1 = greedy decoding)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda/cpu)",
    )

    return parser.parse_args()


@torch.no_grad()
def greedy_decode(
    model: torch.nn.Module,
    src: torch.Tensor,
    src_mask: torch.Tensor,
    max_length: int,
    bos_token_id: int,
    eos_token_id: int,
    device: str,
) -> torch.Tensor:
    """
    Greedy decoding for sequence generation.

    Args:
        model: Transformer model.
        src: Source sequence (1, src_len).
        src_mask: Source mask.
        max_length: Maximum generation length.
        bos_token_id: BOS token ID.
        eos_token_id: EOS token ID.
        device: Device to use.

    Returns:
        Generated sequence (1, gen_len).
    """
    # Encode source
    memory = model.encode(src, src_key_padding_mask=src_mask)

    # Initialize target with BOS token
    tgt = torch.tensor([[bos_token_id]], dtype=torch.long, device=device)

    for _ in range(max_length):
        # Decode
        logits = model.decode(
            tgt=tgt,
            memory=memory,
            memory_key_padding_mask=src_mask,
        )

        # Get next token (greedy)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)

        # Append to target
        tgt = torch.cat([tgt, next_token], dim=1)

        # Stop if EOS token generated
        if next_token.item() == eos_token_id:
            break

    return tgt


def translate(
    model: torch.nn.Module,
    tokenizer: SimpleTokenizer,
    text: str,
    max_length: int,
    device: str,
) -> str:
    """
    Translate text using the model.

    Args:
        model: Transformer model.
        tokenizer: Tokenizer.
        text: Input text.
        max_length: Maximum generation length.
        device: Device to use.

    Returns:
        Translated text.
    """
    model.eval()

    # Encode input
    src_ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_mask = (src == tokenizer.pad_token_id)

    # Generate
    output = greedy_decode(
        model=model,
        src=src,
        src_mask=src_mask,
        max_length=max_length,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        device=device,
    )

    # Decode output
    output_ids = output[0].tolist()
    output_text = tokenizer.decode(output_ids, skip_special_tokens=True)

    return output_text


def main():
    """Main inference function."""
    args = parse_args()

    # Determine device
    if args.device == "cuda" and torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
        print(f"CUDA not available, using CPU")

    print(f"Using device: {device}")

    # Load config
    if args.config is None:
        # Try to find config in checkpoint directory
        checkpoint_dir = os.path.dirname(args.checkpoint)
        config_path = os.path.join(checkpoint_dir, "config.yaml")
        if not os.path.exists(config_path):
            # Try parent directory
            config_path = os.path.join(os.path.dirname(checkpoint_dir), "configs", "default.yaml")
    else:
        config_path = args.config

    print(f"Loading config from {config_path}")
    config = load_config(config_path)

    # Load tokenizer
    checkpoint_dir = os.path.dirname(args.checkpoint)
    vocab_path = os.path.join(checkpoint_dir, "vocab.json")

    print(f"Loading vocabulary from {vocab_path}")
    tokenizer = SimpleTokenizer.load(vocab_path)
    print(f"Vocabulary size: {len(tokenizer)}")

    # Update config
    config.model.vocab_size = len(tokenizer)

    # Create model
    print("Creating model...")
    model = Transformer.from_config(config)
    model = model.to(device)

    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Model loaded (epoch: {checkpoint.get('epoch', 'unknown')})")

    # Process input
    if args.input is not None:
        # Single input
        print(f"\nInput: {args.input}")
        output = translate(model, tokenizer, args.input, args.max_length, device)
        print(f"Output: {output}\n")

    elif args.input_file is not None:
        # Batch processing
        print(f"Processing file: {args.input_file}")

        outputs = []
        with open(args.input_file, 'r', encoding='utf-8') as f:
            for line in f:
                text = line.strip()
                if text:
                    output = translate(model, tokenizer, text, args.max_length, device)
                    outputs.append(output)
                    print(f"Input:  {text}")
                    print(f"Output: {output}")
                    print()

        # Save outputs
        if args.output_file is not None:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                for output in outputs:
                    f.write(output + '\n')
            print(f"Results saved to {args.output_file}")

    else:
        # Interactive mode
        print("\n" + "=" * 80)
        print("Interactive mode - Enter text to translate (Ctrl+C to exit)")
        print("=" * 80 + "\n")

        try:
            while True:
                text = input("Input: ").strip()
                if text:
                    output = translate(model, tokenizer, text, args.max_length, device)
                    print(f"Output: {output}\n")
        except KeyboardInterrupt:
            print("\nExiting...")


if __name__ == "__main__":
    main()
