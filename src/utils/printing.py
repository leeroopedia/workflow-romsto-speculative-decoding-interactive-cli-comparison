"""
Debug visualization helpers for speculative decoding steps.

Provides color-coded terminal output showing which draft tokens were accepted
(green), rejected (red), and the final sampled token (blue) at each step.
"""

from typing import List, Tuple
from termcolor import colored
from torch import Tensor


def token_ids_to_string(token_ids: Tensor, tokenizer) -> str:
    """Convert token IDs to a space-separated string of token strings.

    Args:
        token_ids: Token ID tensor or list.
        tokenizer: HuggingFace tokenizer instance.

    Returns:
        Space-separated string of sub-word tokens.
    """
    strings = tokenizer.convert_ids_to_tokens(token_ids)
    return " ".join(strings)


def end_token_found(location: int) -> None:
    """Print a message indicating an end-of-sequence token was found.

    Args:
        location: Position where the end token was detected.
    """
    print(colored(f"End token found at position {location}", "red"))


def initial_step(token: Tensor, tokenizer) -> None:
    """Print the result of the initial target-model prefill step.

    Args:
        token: The first generated token.
        tokenizer: HuggingFace tokenizer instance.
    """
    print(f"{colored('Initial Step', on_color='on_dark_grey', color='white')} 1 token:")
    print(colored(token_ids_to_string(token, tokenizer), "blue"))


def speculative_step(
    tokenizer,
    current_inputs: Tensor,
    inputs: Tensor,
    n: int,
    prompt_end: int,
    current_position: int,
    corrected_gamma: int,
) -> None:
    """Print a color-coded visualization of one speculative decoding step.

    - Previously generated tokens are shown in default color.
    - Accepted draft tokens appear in green.
    - Rejected draft tokens appear in red.
    - The final sampled token appears in blue.

    Args:
        tokenizer: HuggingFace tokenizer instance.
        current_inputs: Token tensor before correction.
        inputs: Token tensor after correction.
        n: Number of accepted drafts.
        prompt_end: Index where the prompt ends.
        current_position: Current generation position.
        corrected_gamma: Effective number of drafts attempted.
    """
    print(
        f"{colored('Speculative Step', on_color='on_dark_grey', color='white')} "
        f"{n} draft{'s' if n > 1 else ''} + 1 token:"
    )
    print(token_ids_to_string(inputs[0, prompt_end:current_position], tokenizer), end=" ")
    print(
        colored(
            token_ids_to_string(inputs[0, current_position:current_position + n], tokenizer),
            "green",
        ),
        end=(" " if n > 0 else ""),
    )
    print(
        colored(
            token_ids_to_string(
                current_inputs[0, current_position + n:current_position + corrected_gamma],
                tokenizer,
            ),
            "red",
        ),
        end=(" " if n < corrected_gamma else ""),
    )
    print(colored(token_ids_to_string(inputs[..., current_position + n], tokenizer), "blue"))
