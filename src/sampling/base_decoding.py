"""
Standard autoregressive generation baseline.

Generates one token at a time by running a forward pass through the model,
sampling a token, and appending it to the input. This is the conventional
approach and serves as the throughput baseline for comparison against
speculative decoding methods.
"""

import torch
from torch.nn import Module
from src.utils.logits_processor import LogitsProcessor, GreedyProcessor
import src.utils.printing as printing
from typing import List


@torch.no_grad()
def autoregressive_generate(
    inputs: List[int],
    model: Module,
    max_gen_len: int = 40,
    logits_processor: LogitsProcessor = GreedyProcessor(),
    eos_tokens_id: int | List[int] = 1,
    pad_token_id: int = 0,
    use_cache: bool = False,
    debug: bool = False,
) -> List[int]:
    """Generate a token sequence autoregressively.

    Runs the model one token at a time, appending each sampled token to the
    input until a stop token is found or the maximum length is reached.

    Args:
        inputs: Input token IDs (batch size 1).
        model: The language model to use for generation.
        max_gen_len: Maximum number of new tokens to generate.
        logits_processor: Sampling strategy to use.
        eos_tokens_id: End-of-sequence token ID(s).
        pad_token_id: Padding token ID.
        use_cache: Whether to use KV-cache for faster inference.
        debug: Whether to print debug information.

    Returns:
        List of generated token IDs (excluding the prompt).

    Note:
        This method only works for decoder-only models.
    """
    cache = None
    prompt_len = len(inputs)
    max_seq_length = (
        model.config.max_position_embeddings
        if hasattr(model.config, "max_position_embeddings")
        else (
            model.config.max_context_length
            if hasattr(model.config, "max_context_length")
            else 1024
        )
    )
    total_len = min(max_seq_length, prompt_len + max_gen_len)
    input_ids = torch.full(
        (1, total_len), pad_token_id, dtype=torch.long, device=model.device
    )
    input_ids[0, :prompt_len] = torch.tensor(
        inputs, dtype=torch.long, device=model.device
    )

    list_tokens_id = (
        eos_tokens_id if isinstance(eos_tokens_id, list) else [eos_tokens_id]
    )
    stop_tokens = torch.tensor(
        list_tokens_id, dtype=torch.long, device=model.device
    )

    for curr in range(prompt_len, total_len):
        o = model(input_ids[..., :curr], past_key_values=cache, use_cache=use_cache)
        logits = o.logits[..., -1, :]
        probs = logits_processor(logits)
        x = logits_processor.sample(probs)
        input_ids[0, curr] = x
        cache = o.past_key_values

        if torch.isin(x, stop_tokens):
            if debug:
                printing.end_token_found(curr)
            break

    return input_ids[0, prompt_len:curr + 1].tolist()
