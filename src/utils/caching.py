"""
KV-cache pruning utilities for speculative decoding.

When draft tokens are rejected, the corresponding KV-cache entries must be
removed. This module handles pruning for both legacy tuple-of-tuple caches
and the ``DynamicCache`` format introduced in newer Transformers versions.
"""

from typing import Tuple, Union
from torch import Tensor
from transformers.cache_utils import DynamicCache


def prune_cache(
    cache: Union[Tuple[Tuple[Tensor, Tensor]], DynamicCache],
    num_tokens_to_discard: int,
) -> Union[Tuple[Tuple[Tensor, Tensor]], DynamicCache, None]:
    """Prune the KV-cache by removing trailing token entries.

    Dispatches to the appropriate implementation based on cache type.

    Args:
        cache: The KV-cache to be pruned — either a nested tuple or a
            ``DynamicCache`` instance.
        num_tokens_to_discard: Number of trailing tokens to remove.

    Returns:
        The pruned KV-cache, or ``None`` if the input was ``None``.

    Raises:
        ValueError: If the cache type is not supported.
    """
    if cache is None:
        return None
    if isinstance(cache, tuple):
        return prune_tuple_cache(cache, num_tokens_to_discard)
    elif isinstance(cache, DynamicCache):
        return prune_dynamic_cache(cache, num_tokens_to_discard)
    else:
        raise ValueError("Unsupported cache type.")


def prune_tuple_cache(
    cache: Tuple[Tuple[Tensor, Tensor]],
    num_tokens_to_discard: int,
) -> Tuple[Tuple[Tensor, Tensor]]:
    """Prune a tuple-of-tuple KV-cache.

    Works for models whose ``past_key_values`` is structured as a tuple of
    ``(key, value)`` tensors per layer with shape
    ``(batch_size, num_heads, sequence_length, embed_size_per_head)``.

    Args:
        cache: Nested tuple KV-cache.
        num_tokens_to_discard: Number of trailing tokens to remove.

    Returns:
        Pruned KV-cache as a nested tuple.
    """
    if cache is None:
        return None

    new_cache = []
    for layer_cache in cache:
        if layer_cache is None:
            new_cache.append(None)
            continue

        layer = []
        for i in range(len(layer_cache)):
            tensor = layer_cache[i]
            new_tensor = tensor[:, :, :-num_tokens_to_discard, :]
            layer.append(new_tensor)
        new_cache.append(tuple(layer))

    return tuple(new_cache)


def prune_dynamic_cache(
    cache: DynamicCache,
    num_tokens_to_discard: int,
) -> DynamicCache:
    """Prune a ``DynamicCache`` instance in-place.

    Args:
        cache: ``DynamicCache`` instance to prune.
        num_tokens_to_discard: Number of trailing tokens to remove.

    Returns:
        The same ``DynamicCache`` instance, modified in place.
    """
    if cache is None:
        return None

    for layer in range(len(cache)):
        cache.key_cache[layer] = cache.key_cache[layer][:, :, :-num_tokens_to_discard, :]
        cache.value_cache[layer] = cache.value_cache[layer][:, :, :-num_tokens_to_discard, :]
    cache._seen_tokens -= num_tokens_to_discard

    return cache
