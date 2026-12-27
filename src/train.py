"""Train the PyTorch FastText-style classifier and export serving artifacts."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.features import TextFeaturizer
from src.model import FastTextClassifier
from src.tracking import log_artifact_safe, log_metrics_safe, start_tracking_run

PARAMS_PATH = Path("params.yaml")
PREPARED_DIR = Path("data/prepared")
MODELS_DIR = Path("models")
METRICS_PATH = Path("metrics/fasttext.json")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TicketDataset(Dataset):
    def __init__(self, encoded_texts: list[list[int]], labels: list[int]) -> None:
        self.encoded_texts = encoded_texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.encoded_texts[idx], self.labels[idx]


def collate_batch(
    batch: list[tuple[list[int], int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    all_ids: list[int] = []
    offsets: list[int] = []
    labels: list[int] = []
    cursor = 0
    for token_ids, label in batch:
        offsets.append(cursor)
        all_ids.extend(token_ids)
        cursor += len(token_ids)
        labels.append(label)
    return (
        torch.tensor(all_ids, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def evaluate(
    model: FastTextClassifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    preds: list[int] = []
    targets: list[int] = []
    with torch.no_grad():
        for text_ids, offsets, labels in loader:
            text_ids = text_ids.to(device)
            offsets = offsets.to(device)
            logits = model(text_ids, offsets)
            batch_preds = torch.argmax(logits, dim=1).cpu().tolist()
            preds.extend(batch_preds)
            targets.extend(labels.tolist())
    acc = float(accuracy_score(targets, preds))
    macro_f1 = float(f1_score(targets, preds, average="macro"))
    return acc, macro_f1


def train_model() -> dict:
    params = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))
    seed = int(params["data"]["random_seed"])
    feat_cfg = params["features"]
    train_cfg = params["train"]
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv(PREPARED_DIR / "train.csv")
    val_df = pd.read_csv(PREPARED_DIR / "val.csv")
    test_df = pd.read_csv(PREPARED_DIR / "test.csv")

    labels_sorted = sorted(train_df["label"].astype(str).unique().tolist())
    label_to_id = {label: idx for idx, label in enumerate(labels_sorted)}

    featurizer = TextFeaturizer(
        use_bigrams=bool(feat_cfg.get("use_bigrams", True)),
        bigram_buckets=int(feat_cfg.get("bigram_buckets", 50000)),
        max_length=int(feat_cfg.get("max_length", 256)),
    ).fit(
        train_df["text"].astype(str).tolist(),
        max_vocab_size=int(feat_cfg.get("max_vocab_size", 30000)),
        min_freq=int(feat_cfg.get("min_freq", 2)),
    )

    def make_loader(df: pd.DataFrame, shuffle: bool) -> DataLoader:
        encoded = [featurizer.encode(t) for t in df["text"].astype(str).tolist()]
        y = [label_to_id[lbl] for lbl in df["label"].astype(str).tolist()]
        return DataLoader(
            TicketDataset(encoded, y),
            batch_size=int(train_cfg.get("batch_size", 32)),
            shuffle=shuffle,
            collate_fn=collate_batch,
        )

    train_loader = make_loader(train_df, shuffle=True)
    val_loader = make_loader(val_df, shuffle=False)
    test_loader = make_loader(test_df, shuffle=False)

    embedding_dim = int(train_cfg.get("embedding_dim", 50))
    epochs = int(train_cfg.get("epochs", 10))
    lr = float(train_cfg.get("learning_rate", 0.5))
    dropout = float(train_cfg.get("dropout", 0.1))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))
    model_version = str(train_cfg.get("model_version", "fasttext-v1.0.0"))

    model = FastTextClassifier(
        vocab_size=featurizer.total_vocab_size,
        embedding_dim=embedding_dim,
        num_classes=len(labels_sorted),
        dropout=dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    with start_tracking_run(
        run_name=f"fasttext-{model_version}",
        params={
            "embedding_dim": embedding_dim,
            "epochs": epochs,
            "learning_rate": lr,
            "batch_size": int(train_cfg.get("batch_size", 32)),
            "use_bigrams": feat_cfg.get("use_bigrams", True),
            "bigram_buckets": feat_cfg.get("bigram_buckets", 50000),
            "vocab_size": len(featurizer.vocab),
            "total_vocab_size": featurizer.total_vocab_size,
            "random_seed": seed,
            "model_version": model_version,
        },
        tags={"stage": "train", "model_type": "fasttext_embeddingbag"},
    ):
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            for text_ids, offsets, labels in train_loader:
                text_ids = text_ids.to(device)
                offsets = offsets.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                logits = model(text_ids, offsets)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(labels)

            avg_loss = total_loss / max(len(train_df), 1)
            val_acc, val_f1 = evaluate(model, val_loader, device)
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | loss={avg_loss:.4f} | "
                f"val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}"
            )
            log_metrics_safe(
                {
                    "train_loss": avg_loss,
                    "val_accuracy": val_acc,
                    "val_macro_f1": val_f1,
                }
            )
            if val_f1 >= best_val_f1:
                best_val_f1 = val_f1
                best_val_acc = val_acc
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        test_acc, test_f1 = evaluate(model, test_loader, device)

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / "model.pt"
        featurizer_path = MODELS_DIR / "featurizer.json"
        config_path = MODELS_DIR / "config.json"

        torch.save(best_state, model_path)
        featurizer.save(featurizer_path)
        config = {
            "model_version": model_version,
            "labels": labels_sorted,
            "vocab_size": featurizer.total_vocab_size,
            "embedding_dim": embedding_dim,
            "num_classes": len(labels_sorted),
            "dropout": dropout,
            "confidence_threshold": float(
                params.get("serving", {}).get("confidence_threshold", 0.60)
            ),
        }
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

        metrics = {
            "model": "fasttext_pytorch",
            "model_version": model_version,
            "best_epoch": best_epoch,
            "val_accuracy": round(best_val_acc, 4),
            "val_macro_f1": round(best_val_f1, 4),
            "test_accuracy": round(test_acc, 4),
            "test_macro_f1": round(test_f1, 4),
            "train_samples": int(len(train_df)),
            "val_samples": int(len(val_df)),
            "test_samples": int(len(test_df)),
            "vocab_size": len(featurizer.vocab),
            "total_vocab_size": featurizer.total_vocab_size,
        }
        METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        log_metrics_safe(
            {
                "best_val_accuracy": metrics["val_accuracy"],
                "best_val_macro_f1": metrics["val_macro_f1"],
                "test_accuracy": metrics["test_accuracy"],
                "test_macro_f1": metrics["test_macro_f1"],
            }
        )
        for artifact in (config_path, featurizer_path, model_path, METRICS_PATH):
            log_artifact_safe(str(artifact))

    print("FastText metrics:", json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train_model()
