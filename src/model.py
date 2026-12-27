"""PyTorch FastText-style EmbeddingBag text classifier."""

from __future__ import annotations

import torch
from torch import nn


class FastTextClassifier(nn.Module):
    """Mean-pooled EmbeddingBag followed by dropout and a linear classification head."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        num_classes: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            mode="mean",
            sparse=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embedding_dim, num_classes)

        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, text_ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(text_ids, offsets)
        embedded = self.dropout(embedded)
        return self.fc(embedded)
