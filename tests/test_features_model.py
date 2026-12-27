"""Unit tests for text tokenization, stable hashing, bigrams, and FastText model shape."""

from __future__ import annotations

import torch

from src.features import TextFeaturizer, stable_hash, tokenize
from src.model import FastTextClassifier


def test_tokenization() -> None:
    assert tokenize("Hello, World! Error-500: can't login.") == [
        "hello",
        "world",
        "error",
        "500",
        "can't",
        "login",
    ]
    assert tokenize("") == []


def test_stable_hash() -> None:
    h1 = stable_hash("billing\x1frefund", 5000)
    h2 = stable_hash("billing\x1frefund", 5000)
    h3 = stable_hash("login\x1ferror", 5000)
    assert h1 == h2
    assert 0 <= h1 < 5000
    assert 0 <= h3 < 5000


def test_bigram_feature_ids() -> None:
    featurizer = TextFeaturizer(use_bigrams=True, bigram_buckets=100).fit(
        ["login error", "login issue", "payment error"],
        min_freq=1,
    )
    ids = featurizer.encode("login error")
    # 2 unigrams + 1 bigram
    assert len(ids) == 3
    assert ids[2] >= len(featurizer.vocab)
    assert ids[2] < featurizer.total_vocab_size


def test_unknown_words() -> None:
    featurizer = TextFeaturizer(use_bigrams=False).fit(
        ["payment failed", "payment pending"],
        min_freq=1,
    )
    ids = featurizer.encode("completelyunknownword")
    assert ids == [featurizer.unk_id]


def test_model_output_shape() -> None:
    model = FastTextClassifier(vocab_size=200, embedding_dim=16, num_classes=6)
    text_ids = torch.tensor([2, 5, 7, 3, 9], dtype=torch.long)
    offsets = torch.tensor([0, 3], dtype=torch.long)
    logits = model(text_ids, offsets)
    assert logits.shape == (2, 6)
