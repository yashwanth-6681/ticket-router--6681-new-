"""Start MLflow 2.22.0 tracking UI with real repo artifacts & metrics pre-logged."""

from __future__ import annotations

import json
import os
from pathlib import Path

import mlflow
import yaml

EXPERIMENT_NAME = "ticket-router"
DB_PATH = Path("/app/mlflow.db")
ARTIFACT_DIR = Path("/app/mlartifacts")
TRACKING_URI = f"sqlite:///{DB_PATH}"


def seed_experiment() -> None:
    """Seed experiment 'ticket-router' once using real checked-in files (no invented metrics)."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        exp_id = mlflow.create_experiment(
            EXPERIMENT_NAME,
            artifact_location=str(ARTIFACT_DIR),
        )
    else:
        exp_id = experiment.experiment_id

    existing_runs = mlflow.search_runs(experiment_ids=[exp_id], max_results=1)
    if not existing_runs.empty:
        return

    params = {}
    params_path = Path("params.yaml")
    if params_path.exists():
        params = yaml.safe_load(params_path.read_text(encoding="utf-8")) or {}

    # 1. Log baseline run if metrics/baseline.json exists
    baseline_path = Path("metrics/baseline.json")
    if baseline_path.exists():
        base_metrics = json.loads(baseline_path.read_text(encoding="utf-8"))
        base_cfg = params.get("baseline", {})
        with mlflow.start_run(experiment_id=exp_id, run_name="tfidf-baseline"):
            mlflow.set_tags({"stage": "baseline", "source": "baseline.py"})
            mlflow.log_params(
                {
                    "ngram_range": str(base_cfg.get("ngram_range", [1, 2])),
                    "max_features": base_cfg.get("max_features", 25000),
                    "C": base_cfg.get("C", 2.0),
                    "random_seed": params.get("data", {}).get("random_seed", 42),
                }
            )
            for key in ("accuracy", "macro_f1"):
                if key in base_metrics:
                    mlflow.log_metric(f"test_{key}", float(base_metrics[key]))
            mlflow.log_artifact(str(baseline_path))

    # 2. Log FastText run with real config, params, artifacts, and metrics (when present)
    config_path = Path("models/config.json")
    if config_path.exists():
        model_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        train_cfg = params.get("train", {})
        feat_cfg = params.get("features", {})
        dim = int(model_cfg.get("embedding_dim", train_cfg.get("embedding_dim", 50)))
        ng = 2 if feat_cfg.get("use_bigrams", True) else 1
        run_name = f"ticketrouter-fasttext-dim{dim}-ng{ng}"

        with mlflow.start_run(experiment_id=exp_id, run_name=run_name):
            mlflow.set_tags(
                {
                    "stage": "train",
                    "model_type": "fasttext_embeddingbag",
                    "mlflow.source.name": "src/train.py",
                }
            )
            mlflow.log_params(
                {
                    "embedding_dim": dim,
                    "epochs": train_cfg.get("epochs", 10),
                    "learning_rate": train_cfg.get("learning_rate", 0.5),
                    "batch_size": train_cfg.get("batch_size", 32),
                    "use_bigrams": feat_cfg.get("use_bigrams", True),
                    "bigram_buckets": feat_cfg.get("bigram_buckets", 50000),
                    "vocab_size": model_cfg.get("vocab_size"),
                    "num_classes": model_cfg.get("num_classes"),
                    "model_version": model_cfg.get("model_version", "fasttext-v1.0.0"),
                    "confidence_threshold": model_cfg.get("confidence_threshold", 0.60),
                }
            )

            fasttext_metrics_path = Path("metrics/fasttext.json")
            if fasttext_metrics_path.exists():
                ft_metrics = json.loads(fasttext_metrics_path.read_text(encoding="utf-8"))
                for key in ("val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1"):
                    if key in ft_metrics:
                        mlflow.log_metric(key, float(ft_metrics[key]))
                mlflow.log_artifact(str(fasttext_metrics_path))

            for artifact_name in ("config.json", "featurizer.json", "model.pt"):
                art = Path("models") / artifact_name
                if art.exists():
                    mlflow.log_artifact(str(art), artifact_path="model")


def main() -> None:
    seed_experiment()
    port = os.getenv("PORT", "5000")
    os.execvp(
        "mlflow",
        [
            "mlflow",
            "server",
            "--backend-store-uri",
            TRACKING_URI,
            "--artifacts-destination",
            str(ARTIFACT_DIR),
            "--serve-artifacts",
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
            "--workers",
            "1",
        ],
    )


if __name__ == "__main__":
    main()
