"""Production PyTorch FastText predictor loader for TicketRouter."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.features import TextFeaturizer

MODELS_DIR = Path("models")


class TicketPredictor:
    """Loads exported FastText artifacts and runs low-latency CPU inference."""

    def __init__(self, models_dir: str | Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.config: dict[str, Any] = {}
        self.labels: list[str] = []
        self.featurizer: TextFeaturizer | None = None
        self.model = None
        self.model_version = "unavailable"
        self.is_loaded = False
        self._load()

    def _load(self) -> None:
        config_path = self.models_dir / "config.json"
        featurizer_path = self.models_dir / "featurizer.json"
        model_path = self.models_dir / "model.pt"

        if not (config_path.exists() and featurizer_path.exists() and model_path.exists()):
            self.is_loaded = False
            return

        import torch
        from src.model import FastTextClassifier

        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.labels = list(self.config["labels"])
        self.model_version = str(self.config.get("model_version", "fasttext-v1.0.0"))
        self.featurizer = TextFeaturizer.load(featurizer_path)

        self.model = FastTextClassifier(
            vocab_size=int(self.config["vocab_size"]),
            embedding_dim=int(self.config["embedding_dim"]),
            num_classes=int(self.config["num_classes"]),
            dropout=float(self.config.get("dropout", 0.1)),
        )
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.is_loaded = True

    def predict(self, text: str, top_k: int = 3) -> dict[str, Any]:
        if not self.is_loaded or self.model is None or self.featurizer is None:
            raise RuntimeError(
                "Model artifacts not found under models/. Run `python -m src.train` first."
            )

        import torch

        start = time.perf_counter()
        ids = self.featurizer.encode(text)
        text_tensor = torch.tensor(ids, dtype=torch.long)
        offsets = torch.tensor([0], dtype=torch.long)

        with torch.no_grad():
            logits = self.model(text_tensor, offsets)
            probs = torch.softmax(logits, dim=1)[0]

        k = min(top_k, len(self.labels))
        top_probs, top_indices = torch.topk(probs, k=k)
        top_predictions = [
            {
                "queue": self.labels[int(idx)],
                "confidence": round(float(prob), 4),
            }
            for prob, idx in zip(top_probs.tolist(), top_indices.tolist())
        ]
        latency_ms = (time.perf_counter() - start) * 1000.0

        return {
            "predicted_queue": top_predictions[0]["queue"],
            "confidence": top_predictions[0]["confidence"],
            "top_predictions": top_predictions,
            "model_version": self.model_version,
            "inference_latency_ms": round(latency_ms, 2),
        }
