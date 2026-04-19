"""Train Reddit depression text-risk model (binary TF-IDF + logistic baseline)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.evaluation.evaluate_text_risk_model import (
    save_reddit_metrics_json,
    select_best_threshold,
    safe_roc_auc,
    threshold_sweep_report,
)

BASE_DIR = Path(__file__).resolve().parents[2]


def build_pipeline(stop_words: str | None = None) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=15000,
                    min_df=3,
                    ngram_range=(1, 2),
                    stop_words=stop_words,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def train(
    test_size: float = 0.2,
    random_state: int = 42,
    threshold_sweep: tuple[float, ...] = (0.2, 0.25, 0.3, 0.35, 0.4, 0.5),
) -> dict[str, Any]:
    interim_x = BASE_DIR / "data" / "interim" / "reddit_depression" / "X_text.csv"
    interim_y = BASE_DIR / "data" / "interim" / "reddit_depression" / "y_labels.csv"

    X = pd.read_csv(interim_x)["clean_text"]
    y = pd.read_csv(interim_y).iloc[:, 0].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipeline = build_pipeline(stop_words=None)
    pipeline.fit(X_train, y_train)

    pred_probs = pipeline.predict_proba(X_test)[:, 1]
    y_test_arr = np.asarray(y_test).ravel()

    sweep_rows = threshold_sweep_report(y_test_arr, pred_probs, threshold_sweep)
    best = select_best_threshold(sweep_rows)
    best_threshold = float(best["threshold"])
    y_pred = (pred_probs >= best_threshold).astype(int)

    metrics = {
        "f1": float(f1_score(y_test_arr, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test_arr, y_pred, zero_division=0)),
        "roc_auc": safe_roc_auc(y_test_arr, pred_probs),
        "tfidf": {
            "max_features": 15000,
            "min_df": 3,
            "ngram_range": [1, 2],
            "stop_words": None,
        },
        "prediction": {
            "method": "predict_proba_threshold_sweep",
            "best_threshold": best_threshold,
            "threshold_sweep": sweep_rows,
            "threshold_selection": {
                "primary_metric": "f1",
                "tie_break_metric": "recall",
            },
        },
        "random_state": random_state,
        "test_size": test_size,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
    }

    models_dir = BASE_DIR / "outputs" / "models"
    metrics_dir = BASE_DIR / "outputs" / "metrics"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline.named_steps["tfidf"], models_dir / "reddit_tfidf_vectorizer.pkl")
    joblib.dump(pipeline.named_steps["clf"], models_dir / "reddit_text_risk_clf.pkl")
    joblib.dump(pipeline, models_dir / "reddit_text_risk_pipeline.pkl")

    metrics_path = metrics_dir / "reddit_text_risk_metrics.json"
    save_reddit_metrics_json(metrics, metrics_path)

    print("Best threshold:", best_threshold)
    print("F1:", metrics["f1"])
    print("Precision:", metrics["precision"])
    print("Recall:", metrics["recall"])
    print("ROC-AUC:", metrics["roc_auc"])
    print(classification_report(y_test_arr, y_pred, zero_division=0))

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "metrics_path": metrics_path,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "pred_probs": pred_probs,
        "best_threshold": best_threshold,
    }


if __name__ == "__main__":
    train()
