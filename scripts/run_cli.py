#!/usr/bin/env python3
"""
Launch the Speculative Decoding Interactive CLI Comparison tool.

Usage:
    python scripts/run_cli.py --device cuda
    python scripts/run_cli.py --target meta-llama/Llama-3.2-3B-Instruct \\
                               --drafter meta-llama/Llama-3.2-1B-Instruct
    python scripts/run_cli.py --help

Once running, type prompts to generate text or use slash commands:
    /help              Show all available commands
    /speculative       Toggle speculative decoding on/off
    /ngram             Toggle n-gram assisted generation on/off
    /target            Toggle baseline autoregressive generation on/off
    /gamma <value>     Set number of draft tokens per step
    /length <value>    Set maximum generation length
    /processor <name>  Change sampling strategy (greedy/topk/nucleus/...)
    /debug             Toggle debug visualization
    /quit              Exit the CLI
"""

import argparse
import sys
import os

# Add project root to path so src package is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.cli import InferenceCLI


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive CLI for comparing speculative decoding strategies.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Compute device: 'cuda' or 'cpu' (default: cuda)",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="meta-llama/Llama-3.2-3B-Instruct",
        help="HuggingFace model ID for the target model",
    )
    parser.add_argument(
        "--drafter",
        type=str,
        default="meta-llama/Llama-3.2-1B-Instruct",
        help="HuggingFace model ID for the drafter model",
    )
    parser.add_argument(
        "--no-quantize-target",
        action="store_true",
        help="Disable int8 quantization for the target model",
    )
    parser.add_argument(
        "--no-quantize-drafter",
        action="store_true",
        help="Disable int8 quantization for the drafter model",
    )

    args = parser.parse_args()

    InferenceCLI(
        device=args.device,
        target_model=args.target,
        drafter_model=args.drafter,
        target_quantize=not args.no_quantize_target,
        drafter_quantize=not args.no_quantize_drafter,
    )


if __name__ == "__main__":
    main()
