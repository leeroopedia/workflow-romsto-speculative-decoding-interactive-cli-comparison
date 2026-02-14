"""
N-gram storage implementations for draft token prediction.

Provides an abstract ``INgramStorage`` interface and two concrete
implementations:

- ``OneLevelNGramStorage``: Uses a single fixed n-gram order.
- ``NGramStorage``: Multi-level storage that tries the longest context first
  and falls back to shorter contexts.

These storages learn n-gram statistics from the prompt and from accepted
tokens during generation, replacing the drafter model in NASD.
"""

import abc
from typing import Tuple
import torch


class INgramStorage(abc.ABC):
    """Abstract interface for n-gram based draft token prediction.

    Dynamically learns n-gram statistics from observed tokens and predicts
    the most likely next token given an (n-1)-token context.

    Args:
        n: N-gram order (must be > 1).
        vocab_size: Size of the token vocabulary.
    """

    def __init__(self, n: int, vocab_size: int):
        assert n > 1, "n should be greater than 1"
        self.n = n
        self.vocab_size = vocab_size

    @abc.abstractmethod
    def next_token(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict the next token based on trailing context.

        Args:
            input_ids: Tensor of shape ``(batch_size, seq_len)``.

        Returns:
            A tuple of:
            - Predicted token tensor of shape ``(batch_size,)``.
            - Boolean tensor indicating whether a prediction was found.
        """
        pass

    @abc.abstractmethod
    def has_gram(self, ngram: torch.Tensor) -> bool:
        """Check whether an n-gram has been observed.

        Args:
            ngram: Tensor of shape ``(self.n,)``.

        Returns:
            ``True`` if the n-gram has been recorded.
        """
        pass

    @abc.abstractmethod
    def update(self, input_ids: torch.Tensor, next_tokens: torch.Tensor) -> None:
        """Record new n-gram observations.

        Args:
            input_ids: Context tensor of shape ``(batch_size, seq_len)``.
            next_tokens: Observed next tokens of shape ``(batch_size, 1+)``.
        """
        pass

    @abc.abstractmethod
    def initialize(self, input_ids: torch.Tensor) -> None:
        """Seed the storage with all n-grams from a prompt.

        Args:
            input_ids: Prompt tensor of shape ``(batch_size, seq_len)``.
        """
        pass

    @abc.abstractmethod
    def reset(self) -> None:
        """Clear all stored n-gram statistics."""
        pass


class OneLevelNGramStorage(INgramStorage):
    """Fixed-order n-gram storage.

    Only tracks n-grams of exactly the configured order. Simpler but less
    flexible than the multi-level ``NGramStorage``.
    """

    def __init__(self, n: int, vocab_size: int):
        super().__init__(n, vocab_size)
        self.counts: dict = {}
        self.ngrams: dict = {}

    def next_token(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = torch.randint(self.vocab_size, size=(input_ids.shape[0],))
        known = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for i, seq in enumerate(input_ids):
            if seq.shape[0] < self.n - 1:
                continue
            gram = tuple(seq[-(self.n - 1):].tolist())
            if gram in self.ngrams:
                out[i] = self.ngrams[gram]
                known[i] = True
        return out, known

    def has_gram(self, ngram: torch.Tensor) -> bool:
        if ngram.shape[0] < self.n:
            return False
        gram = tuple(ngram[-(self.n - 1):].tolist())
        if gram not in self.counts:
            return False
        return ngram[-1].item() in self.counts[gram]

    def update(self, input_ids: torch.Tensor, next_tokens: torch.Tensor) -> None:
        for i, seq in enumerate(input_ids):
            if seq.shape[0] < self.n:
                continue
            gram = tuple(seq[-(self.n - 1):].tolist())
            tokens = next_tokens[i].tolist()
            if gram not in self.counts:
                self.counts[gram] = {}
            if gram not in self.ngrams:
                self.ngrams[gram] = tokens[0]
            for token in tokens:
                if token not in self.counts[gram]:
                    self.counts[gram][token] = 1
                else:
                    current = self.counts[gram][token] + 1
                    self.counts[gram][token] = current
                    if current > self.counts[gram][self.ngrams[gram]]:
                        self.ngrams[gram] = token

    def initialize(self, input_ids: torch.Tensor) -> None:
        for seq in input_ids:
            for i in range(seq.shape[0] - self.n + 1):
                gram = tuple(seq[i:i + self.n - 1].tolist())
                token = seq[i + self.n - 1].item()
                if gram not in self.counts:
                    self.counts[gram] = {}
                if gram not in self.ngrams:
                    self.ngrams[gram] = token
                if token not in self.counts[gram]:
                    self.counts[gram][token] = 1
                else:
                    self.counts[gram][token] += 1
                    if self.counts[gram][token] > self.counts[gram][self.ngrams[gram]]:
                        self.ngrams[gram] = token

    def reset(self) -> None:
        self.counts = {}
        self.ngrams = {}


class NGramStorage(INgramStorage):
    """Multi-level n-gram storage with fallback.

    Maintains n-gram statistics for all orders from 2 up to ``n``. When
    predicting the next token, tries the longest context first and falls
    back to shorter contexts if no match is found.
    """

    def __init__(self, n: int, vocab_size: int):
        super().__init__(n, vocab_size)
        self.counts: dict = {}
        self.ngrams: dict = {}

    def next_token(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = torch.randint(self.vocab_size, size=(input_ids.shape[0],))
        known = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for i, seq in enumerate(input_ids):
            if seq.shape[0] < 1:
                continue
            for j in range(min(self.n - 1, seq.shape[0]), 1, -1):
                gram = tuple(seq[-j:].tolist())
                if gram in self.ngrams[j]:
                    out[i] = self.ngrams[j][gram]
                    known[i] = True
                    break
        return out, known

    def has_gram(self, ngram: torch.Tensor) -> bool:
        if ngram.shape[0] < 1:
            return False
        for j in range(min(self.n - 1, ngram.shape[0]), 1, -1):
            gram = tuple(ngram[-j:].tolist())
            if gram not in self.counts[j]:
                continue
            if ngram[-1].item() in self.counts[j][gram]:
                return True
        return False

    def update(self, input_ids: torch.Tensor, next_tokens: torch.Tensor) -> None:
        for i, seq in enumerate(input_ids):
            if seq.shape[0] < 1:
                continue
            for j in range(min(self.n - 1, seq.shape[0]), 1, -1):
                gram = tuple(seq[-j:].tolist())
                tokens = next_tokens[i].tolist()
                if j not in self.counts:
                    self.counts[j] = {}
                if j not in self.ngrams:
                    self.ngrams[j] = {}
                if gram not in self.counts[j]:
                    self.counts[j][gram] = {}
                if gram not in self.ngrams[j]:
                    self.ngrams[j][gram] = tokens[0]
                for token in tokens:
                    if token not in self.counts[j][gram]:
                        self.counts[j][gram][token] = 1
                    else:
                        current = self.counts[j][gram][token] + 1
                        self.counts[j][gram][token] = current
                        if current > self.counts[j][gram][self.ngrams[j][gram]]:
                            self.ngrams[j][gram] = token

    def initialize(self, input_ids: torch.Tensor) -> None:
        for seq in input_ids:
            for i in range(seq.shape[0]):
                for j in range(min(self.n - 1, i), 1, -1):
                    gram = tuple(seq[i - j:i].tolist())
                    token = seq[i].item()
                    if j not in self.counts:
                        self.counts[j] = {}
                    if j not in self.ngrams:
                        self.ngrams[j] = {}
                    if gram not in self.counts[j]:
                        self.counts[j][gram] = {}
                    if gram not in self.ngrams[j]:
                        self.ngrams[j][gram] = token
                    if token not in self.counts[j][gram]:
                        self.counts[j][gram][token] = 1
                    else:
                        self.counts[j][gram][token] += 1
                        if self.counts[j][gram][token] > self.counts[j][gram][self.ngrams[j][gram]]:
                            self.ngrams[j][gram] = token

    def reset(self) -> None:
        self.counts = {}
        self.ngrams = {}
