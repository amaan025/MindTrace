"""Train and persist GoEmotions TF-IDF + One-vs-Rest logistic baseline."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from src.evaluation.evaluate_emotion_model import (
    DEFAULT_THRESHOLD_SWEEP,
    global_f1_scores,
    predict_multilabel_from_probs,
    print_threshold_sweep_report,
    print_top_bottom_summary,
    run_threshold_sweep_and_predict,
    save_evaluation_artifacts,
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
                OneVsRestClassifier(
                    LogisticRegression(max_iter=1000, class_weight="balanced")
                ),
            ),
        ]
    )


def train(
    test_size: float = 0.2,
    random_state: int = 42,
    compare_stopwords: bool = True,
    sweep_thresholds: tuple[float, ...] = DEFAULT_THRESHOLD_SWEEP,
) -> dict[str, Any]:
    """Load interim data, train/test split, threshold sweep on holdout, save artifacts."""
    interim_x = BASE_DIR / "data" / "interim" / "goemotions" / "X_text.csv"
    interim_y = BASE_DIR / "data" / "interim" / "goemotions" / "y_labels.csv"

    X = pd.read_csv(interim_x)
    y = pd.read_csv(interim_y)
    y = y.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X["clean_text"], y, test_size=test_size, random_state=random_state
    )

    models_dir = BASE_DIR / "outputs" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    label_cols = list(y.columns)

    pipeline = build_pipeline(stop_words=None)
    pipeline.fit(X_train, y_train)
    pred_probs = pipeline.predict_proba(X_test)

    sweep_rows, best_threshold, y_pred = run_threshold_sweep_and_predict(
        y_test, pred_probs, sweep_thresholds
    )
    micro_f1, macro_f1 = global_f1_scores(y_test, y_pred)

    metrics: dict[str, Any] = {
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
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
                "primary_metric": "macro_f1",
                "tie_break_metric": "micro_f1",
            },
        },
        "random_state": random_state,
        "test_size": test_size,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_labels": int(y.shape[1]),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
    }

    if compare_stopwords:
        pipeline_sw = build_pipeline(stop_words="english")
        pipeline_sw.fit(X_train, y_train)
        pred_probs_sw = pipeline_sw.predict_proba(X_test)
        y_pred_sw = predict_multilabel_from_probs(pred_probs_sw, best_threshold)
        micro_sw, macro_sw = global_f1_scores(y_test, y_pred_sw)
        metrics["stopwords_ablation"] = {
            "stop_words": "english",
            "micro_f1": micro_sw,
            "macro_f1": macro_sw,
            "threshold_used": best_threshold,
            "note": (
                "English stopwords remove negation cues (not/no/never); "
                "compare F1 to primary — often worse for affective text."
            ),
        }
        print("=== Ablation: stop_words='english' (same best threshold) ===")
        print("Micro F1:", micro_sw)
        print("Macro F1:", macro_sw)

    print_threshold_sweep_report(sweep_rows, best_threshold)
    print("\n=== Primary (stop_words=None, best threshold) ===")
    print("Best threshold:", best_threshold)
    print("Micro F1:", micro_f1)
    print("Macro F1:", macro_f1)
    print(classification_report(y_test, y_pred, zero_division=0))

    paths = save_evaluation_artifacts(metrics, y_test, y_pred, label_cols)
    print_top_bottom_summary(y_test, y_pred, label_cols, k=10)

    joblib.dump(pipeline.named_steps["tfidf"], models_dir / "tfidf_vectorizer.pkl")
    joblib.dump(pipeline.named_steps["clf"], models_dir / "emotion_ovr_clf.pkl")
    joblib.dump(pipeline, models_dir / "emotion_pipeline.pkl")

    return {
        "pipeline": pipeline,
        "metrics": metrics,
        "metrics_path": paths["metrics_json"],
        "models_dir": models_dir,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "label_cols": label_cols,
        "best_threshold": best_threshold,
    }


if __name__ == "__main__":
    train()
