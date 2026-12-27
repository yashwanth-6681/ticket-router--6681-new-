"""MLflow experiment tracking helpers."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Iterator

EXPERIMENT_NAME = "ticket-router"


def get_tracking_uri() -> str:
    """Read MLFLOW_TRACKING_URI from env or default to a local SQLite MLflow DB."""
    return os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


@contextmanager
def start_tracking_run(
    run_name: str,
    params: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
) -> Iterator[Any]:
    """Start an MLflow run if MLflow is installed; otherwise yield None gracefully."""
    try:
        import mlflow
    except ImportError:
        yield None
        return

    mlflow.set_tracking_uri(get_tracking_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=run_name) as run:
        if tags:
            mlflow.set_tags(tags)
        if params:
            mlflow.log_params(params)
        yield run


def log_metrics_safe(metrics: dict[str, float]) -> None:
    """Log numeric metrics to active MLflow run if available."""
    try:
        import mlflow

        if mlflow.active_run() is not None:
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    except ImportError:
        return


def log_artifact_safe(path: str) -> None:
    """Log an artifact file to the active MLflow run if available."""
    try:
        import mlflow

        if mlflow.active_run() is not None:
            mlflow.log_artifact(path)
    except ImportError:
        return
