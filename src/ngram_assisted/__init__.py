"""N-gram assisted speculative decoding — uses n-gram statistics instead of a drafter model."""

from .ngram_storage import INgramStorage, OneLevelNGramStorage, NGramStorage
from .ngram_assisted import ngram_assisted_speculative_generate
