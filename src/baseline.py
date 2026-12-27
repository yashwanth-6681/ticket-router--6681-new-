"""Classical TF-IDF + Logistic Regression baseline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from src.tracking import log_artifact_safe, log_metrics_safe, start_tracking_run

PARAMS_PATH = Path("params.yaml")
PREPARED_DIR = Path("data/prepared")
METRICS_PATH = Path("metrics/baseline.json")


def run_baseline() -> dict:
    params = yaml.safe_load(PARAMS_PATH.read_text(encoding="utf-8"))
    seed = int(params["data"]["random_seed"])
    base_cfg = params["baseline"]

    train_df = pd.read_csv(PREPARED_DIR / "train.csv")
    test_df = pd.read_csv(PREPARED_DIR / "test.csv")

    ngram_low, ngram_high = base_cfg.get("ngram_range", [1, 2])
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(int(ngram_low), int(ngram_high)),
                    max_features=int(base_cfg.get("max_features", 25000)),
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=float(base_cfg.get("C", 2.0)),
                    max_iter=int(base_cfg.get("max_iter", 1000)),
                    random_state=seed,
                ),
            ),
        ]
    )

    pipeline.fit(train_df["text"].astype(str), train_df["label"].astype(str))
    preds = pipeline.predict(test_df["text"].astype(str))
    y_true = test_df["label"].astype(str)

    metrics = {
        "model": "tfidf_logreg",
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro")), 4),
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "num_classes": int(train_df["label"].nunique()),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    with start_tracking_run(
        run_name="tfidf-baseline",
        params={
            "ngram_range": f"{ngram_low}-{ngram_high}",
            "max_features": base_cfg.get("max_features", 25000),
            "C": base_cfg.get("C", 2.0),
            "random_seed": seed,
        },
        tags={"stage": "baseline"},
    ):
        log_metrics_safe(
            {"test_accuracy": metrics["accuracy"], "test_macro_f1": metrics["macro_f1"]}
        )
        log_artifact_safe(str(METRICS_PATH))

    print("Baseline metrics:", json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    run_baseline()
