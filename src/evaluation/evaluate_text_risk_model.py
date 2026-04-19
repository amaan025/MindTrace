"""Evaluate saved Reddit text-risk (depression) binary classifier."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[2]

DEFAULT_PIPELINE_PATH = BASE_DIR / "outputs" / "models" / "reddit_text_risk_pipeline.pkl"
METRICS_JSON = BASE_DIR / "outputs" / "metrics" / "reddit_text_risk_metrics.json"
DEFAULT_THRESHOLD_SWEEP = (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)


def load_reddit_pipeline(path: Path | None = None):
    path = path or DEFAULT_PIPELINE_PATH
    return joblib.load(path)


def load_reddit_interim() -> tuple[pd.Series, pd.Series]:
    interim_x = BASE_DIR / "data" / "interim" / "reddit_depression" / "X_text.csv"
    interim_y = BASE_DIR / "data" / "interim" / "reddit_depression" / "y_labels.csv"
    X = pd.read_csv(interim_x)["clean_text"]
    y = pd.read_csv(interim_y).iloc[:, 0].astype(int)
    return X, y


def threshold_sweep_report(
    y_test: np.ndarray | pd.Series,
    pred_probs: np.ndarray,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLD_SWEEP,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    y_test = np.asarray(y_test).ravel()
    for t in thresholds:
        y_pred_t = (pred_probs >= t).astype(int)
        rows.append(
            {
                "threshold": float(t),
                "f1": float(f1_score(y_test, y_pred_t, zero_division=0)),
                "precision": float(precision_score(y_test, y_pred_t, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred_t, zero_division=0)),
            }
        )
    return rows


def select_best_threshold(sweep_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Primary: F1. Tie-break: recall (catching distress-heavy text)."""
    return max(sweep_rows, key=lambda r: (r["f1"], r["recall"]))


def safe_roc_auc(y_true: np.ndarray, pred_probs: np.ndarray) -> float:
    y_true = np.asarray(y_true).ravel()
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, pred_probs))


def save_reddit_metrics_json(metrics: dict[str, Any], path: Path | None = None) -> Path:
    path = path or METRICS_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return path


def false_negative_examples(
    X_test: pd.Series,
    y_test: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    n: int = 10,
) -> pd.DataFrame:
    """True positive class (1) predicted as 0."""
    mask = (np.asarray(y_test).ravel() == 1) & (np.asarray(y_pred).ravel() == 0)
    return (
        pd.DataFrame({"text": X_test.values, "y_true": y_test, "y_pred": y_pred})[mask]
        .head(n)
        .reset_index(drop=True)
    )


def false_positive_examples(
    X_test: pd.Series,
    y_test: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    n: int = 10,
) -> pd.DataFrame:
    """True negative predicted as 1."""
    mask = (np.asarray(y_test).ravel() == 0) & (np.asarray(y_pred).ravel() == 1)
    return (
        pd.DataFrame({"text": X_test.values, "y_true": y_test, "y_pred": y_pred})[mask]
        .head(n)
        .reset_index(drop=True)
    )


def run_standalone_evaluation(
    test_size: float = 0.2,
    random_state: int = 42,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLD_SWEEP,
    pipeline_path: Path | None = None,
) -> dict[str, Any]:
    """
    Load saved pipeline + interim data, stratified holdout, sweep thresholds,
    save reddit_text_risk_metrics.json (same path as training).
    """
    pipeline = load_reddit_pipeline(pipeline_path)
    X, y = load_reddit_interim()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    pred_probs = pipeline.predict_proba(X_test)[:, 1]
    y_test_arr = np.asarray(y_test).ravel()

    sweep_rows = threshold_sweep_report(y_test_arr, pred_probs, thresholds)
    best = select_best_threshold(sweep_rows)
    best_t = float(best["threshold"])
    y_pred = (pred_probs >= best_t).astype(int)

    metrics: dict[str, Any] = {
        "f1": float(f1_score(y_test_arr, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test_arr, y_pred, zero_division=0)),
        "roc_auc": safe_roc_auc(y_test_arr, pred_probs),
        "prediction": {
            "method": "predict_proba_threshold_sweep",
            "best_threshold": best_t,
            "threshold_sweep": sweep_rows,
            "threshold_selection": {
                "primary_metric": "f1",
                "tie_break_metric": "recall",
            },
        },
        "evaluation_mode": "standalone_from_saved_pipeline",
        "test_size": test_size,
        "random_state": random_state,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
    }

    save_reddit_metrics_json(metrics)
    print("Best threshold:", best_t)
    print("F1:", metrics["f1"])
    print("Precision:", metrics["precision"])
    print("Recall:", metrics["recall"])
    print("ROC-AUC:", metrics["roc_auc"])
    print(classification_report(y_test_arr, y_pred, zero_division=0))

    return {
        "metrics": metrics,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "pred_probs": pred_probs,
        "best_threshold": best_t,
    }


if __name__ == "__main__":
    run_standalone_evaluation()
