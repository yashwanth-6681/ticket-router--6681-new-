"""Deterministic text tokenization, stable hashing, and hashed bigram featurizer."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def tokenize(text: str) -> list[str]:
    """Lowercase and extract alphanumeric word tokens."""
    if not text:
        return []
    return TOKEN_PATTERN.findall(text.lower())


def stable_hash(value: str, num_buckets: int) -> int:
    """Deterministic cross-process hash mapped into [0, num_buckets)."""
    if num_buckets <= 0:
        raise ValueError("num_buckets must be positive")
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) % num_buckets


class TextFeaturizer:
    """FastText-style vocabulary + hashed word bigram featurizer."""

    def __init__(
        self,
        vocab: dict[str, int] | None = None,
        use_bigrams: bool = True,
        bigram_buckets: int = 50000,
        max_length: int = 256,
    ) -> None:
        self.vocab: dict[str, int] = vocab or {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.use_bigrams = use_bigrams
        self.bigram_buckets = bigram_buckets
        self.max_length = max_length

    @property
    def pad_id(self) -> int:
        return self.vocab[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.vocab[UNK_TOKEN]

    @property
    def total_vocab_size(self) -> int:
        """Total embedding table size including unigrams and bigram hash buckets."""
        return len(self.vocab) + (self.bigram_buckets if self.use_bigrams else 0)

    def fit(
        self,
        texts: Iterable[str],
        max_vocab_size: int = 30000,
        min_freq: int = 2,
    ) -> "TextFeaturizer":
        """Build word vocabulary from training texts only."""
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(tokenize(text))

        vocab: dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for token, count in counter.most_common():
            if count < min_freq:
                continue
            if len(vocab) >= max_vocab_size:
                break
            vocab[token] = len(vocab)

        self.vocab = vocab
        return self

    def bigram_feature_id(self, first: str, second: str) -> int:
        """Map a word bigram into the dedicated hash bucket region after word IDs."""
        bucket = stable_hash(f"{first}\x1f{second}", self.bigram_buckets)
        return len(self.vocab) + bucket

    def encode(self, text: str) -> list[int]:
        """Convert text into unigram IDs plus optional hashed bigram IDs."""
        tokens = tokenize(text)[: self.max_length]
        if not tokens:
            return [self.unk_id]

        ids = [self.vocab.get(tok, self.unk_id) for tok in tokens]
        if self.use_bigrams and len(tokens) > 1:
            ids.extend(
                self.bigram_feature_id(tokens[i], tokens[i + 1])
                for i in range(len(tokens) - 1)
            )
        return ids

    def to_dict(self) -> dict:
        return {
            "vocab": self.vocab,
            "use_bigrams": self.use_bigrams,
            "bigram_buckets": self.bigram_buckets,
            "max_length": self.max_length,
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TextFeaturizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            vocab=data["vocab"],
            use_bigrams=bool(data.get("use_bigrams", True)),
            bigram_buckets=int(data.get("bigram_buckets", 50000)),
            max_length=int(data.get("max_length", 256)),
        )
