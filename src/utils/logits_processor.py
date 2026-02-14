"""
Sampling strategy hierarchy for LLM token generation.

Provides an abstract LogitsProcessor base class and concrete implementations
for greedy, multinomial, top-k, nucleus (top-p), and combined top-k + nucleus
sampling strategies.
"""

import abc
import torch
from torch import Tensor
from torch.nn import functional as F


class LogitsProcessor(abc.ABC):
    """Abstract base class for logits processors used during sampling.

    Each processor converts raw logits into a probability distribution and
    provides a method to sample a token from that distribution.

    Args:
        temperature: Softmax temperature. Higher values produce more uniform
            distributions; lower values sharpen the distribution.
    """

    def __init__(self, temperature: float):
        self.temperature = temperature

    def __call__(self, logits: Tensor) -> Tensor:
        """Process logits and return a probability distribution.

        Args:
            logits: Raw logits tensor of shape ``(..., vocab_size)``.

        Returns:
            Probability tensor of the same shape, after processing and softmax.
        """
        proc = self._process(logits)
        return F.softmax(proc / self.temperature, dim=-1)

    @abc.abstractmethod
    def _process(self, logits: Tensor) -> Tensor:
        """Apply strategy-specific processing to logits before softmax."""
        pass

    @abc.abstractmethod
    def sample(self, probs: Tensor) -> Tensor:
        """Sample a token index from the probability distribution.

        Args:
            probs: Probability tensor of shape ``(..., vocab_size)``.

        Returns:
            Sampled token index tensor.
        """
        pass


class GreedyProcessor(LogitsProcessor):
    """Greedy sampling — always selects the most probable token."""

    def __init__(self, temperature: float = 1):
        super().__init__(temperature)

    def _process(self, logits: Tensor) -> Tensor:
        return logits

    def sample(self, probs: Tensor) -> Tensor:
        return torch.argmax(probs, dim=-1).unsqueeze(-1)


class MultinomialProcessor(LogitsProcessor):
    """Multinomial sampling — randomly samples proportional to probabilities."""

    def __init__(self, temperature: float):
        super().__init__(temperature)

    def _process(self, logits: Tensor) -> Tensor:
        return logits

    def sample(self, probs: Tensor) -> Tensor:
        return torch.multinomial(probs, num_samples=1)


class TopKProcessor(MultinomialProcessor):
    """Top-k sampling — restricts sampling to the *k* most probable tokens.

    Args:
        temperature: Softmax temperature.
        top_k: Number of top tokens to keep.
    """

    def __init__(self, temperature: float, top_k: int):
        super().__init__(temperature)
        self.top_k = top_k

    def _process(self, logits: Tensor) -> Tensor:
        top_k = min(self.top_k, logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, top_k, dim=-1)[0][..., -1, None]
        logits[indices_to_remove] = -1e20
        return logits


class NucleusProcessor(MultinomialProcessor):
    """Nucleus (top-p) sampling — keeps the smallest set of tokens whose
    cumulative probability exceeds *top_p*.

    Args:
        temperature: Softmax temperature.
        top_p: Cumulative probability threshold.
    """

    def __init__(self, temperature: float, top_p: float):
        super().__init__(temperature)
        self.top_p = top_p

    def _process(self, logits: Tensor) -> Tensor:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > self.top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        sorted_logits[sorted_indices_to_remove] = -1e20
        logits = torch.gather(sorted_logits, -1, sorted_indices.argsort(-1))
        return logits


class TopKNucleusProcessor(MultinomialProcessor):
    """Combined top-k + nucleus sampling.

    First applies top-k filtering, then nucleus filtering on the remaining tokens.

    Args:
        temperature: Softmax temperature.
        top_k: Number of top tokens to keep.
        top_p: Cumulative probability threshold.
    """

    def __init__(self, temperature: float, top_k: int, top_p: float):
        super().__init__(temperature)
        self.top_k = top_k
        self.top_p = top_p

    def _process(self, logits: Tensor) -> Tensor:
        top_k = min(self.top_k, logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, top_k, dim=-1)[0][..., -1, None]
        logits[indices_to_remove] = -1e20
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > self.top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        sorted_logits[sorted_indices_to_remove] = -1e20
        logits = torch.gather(sorted_logits, -1, sorted_indices.argsort(-1))
        return logits
