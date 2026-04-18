"""Evaluate saved GoEmotions pipeline: holdout metrics, threshold sweep, per-label export."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[2]

DEFAULT_THRESHOLD_SWEEP = (0.2, 0.25, 0.3, 0.35, 0.4, 0.5)

METRICS_JSON = BASE_DIR / "outputs" / "metrics" / "emotion_metrics.json"
PER_LABEL_CSV = BASE_DIR / "outputs" / "metrics" / "emotion_per_label_metrics.csv"
LABEL_ORDER_JSON = BASE_DIR / "outputs" / "metrics" / "emotion_label_order.json"
DEFAULT_PIPELINE_PATH = BASE_DIR / "outputs" / "models" / "emotion_pipeline.pkl"


def load_emotion_pipeline(path: Path | None = None):
    path = path or DEFAULT_PIPELINE_PATH
    return joblib.load(path)


def load_goemotions_interim() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw interim X (with clean_text) and multilabel y."""
    interim_x = BASE_DIR / "data" / "interim" / "goemotions" / "X_text.csv"
    interim_y = BASE_DIR / "data" / "interim" / "goemotions" / "y_labels.csv"
    X = pd.read_csv(interim_x)
    y = pd.read_csv(interim_y)
    y = y.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    return X, y


def predict_multilabel_from_probs(probs: np.ndarray, threshold: float) -> np.ndarray:
    return (probs >= threshold).astype(int)


def global_f1_scores(y_test: pd.DataFrame, y_pred: np.ndarray) -> tuple[float, float]:
    micro = f1_score(y_test, y_pred, average="micro", zero_division=0)
    macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    return float(micro), float(macro)


def threshold_sweep_report(
    y_test: pd.DataFrame,
    pred_probs: np.ndarray,
    sweep_thresholds: tuple[float, ...] = DEFAULT_THRESHOLD_SWEEP,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for t in sweep_thresholds:
        y_pred_t = predict_multilabel_from_probs(pred_probs, t)
        micro, macro = global_f1_scores(y_test, y_pred_t)
        rows.append({"threshold": float(t), "micro_f1": micro, "macro_f1": macro})
    return rows


def select_best_threshold(sweep_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Primary: macro F1. Tie-break: micro F1."""
    return max(sweep_rows, key=lambda r: (r["macro_f1"], r["micro_f1"]))


def run_threshold_sweep_and_predict(
    y_test: pd.DataFrame,
    pred_probs: np.ndarray,
    sweep_thresholds: tuple[float, ...] = DEFAULT_THRESHOLD_SWEEP,
) -> tuple[list[dict[str, Any]], float, np.ndarray]:
    rows = threshold_sweep_report(y_test, pred_probs, sweep_thresholds)
    best = select_best_threshold(rows)
    t_best = float(best["threshold"])
    y_pred = predict_multilabel_from_probs(pred_probs, t_best)
    return rows, t_best, y_pred


def per_label_metrics_dataframe(
    y_test: pd.DataFrame,
    y_pred: np.ndarray,
    label_cols: list[str],
) -> pd.DataFrame:
    report = classification_report(
        y_test,
        y_pred,
        target_names=label_cols,
        output_dict=True,
        zero_division=0,
    )
    summary = {"micro avg", "macro avg", "weighted avg", "samples avg", "accuracy"}
    rows = []
    for label, d in report.items():
        if label in summary or not isinstance(d, dict):
            continue
        rows.append(
            {
                "label": label,
                "precision": d["precision"],
                "recall": d["recall"],
                "f1-score": d["f1-score"],
                "support": int(d["support"]),
            }
        )
    return pd.DataFrame(rows)


def save_per_label_metrics_csv(
    y_test: pd.DataFrame,
    y_pred: np.ndarray,
    label_cols: list[str],
    path: Path | None = None,
) -> Path:
    path = path or PER_LABEL_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    df = per_label_metrics_dataframe(y_test, y_pred, label_cols)
    df.to_csv(path, index=False)
    return path


def save_label_order(label_cols: list[str], path: Path | None = None) -> Path:
    path = path or LABEL_ORDER_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(label_cols, f, indent=2)
    return path


def save_emotion_metrics_json(metrics: dict[str, Any], path: Path | None = None) -> Path:
    path = path or METRICS_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return path


def summarize_top_bottom_labels(
    y_test: pd.DataFrame,
    y_pred: np.ndarray,
    label_cols: list[str],
    *,
    k: int = 10,
) -> dict[str, pd.DataFrame]:
    """Optional: worst and best labels by F1 on the holdout."""
    df = per_label_metrics_dataframe(y_test, y_pred, label_cols)
    df_sorted = df.sort_values("f1-score")
    return {
        "worst_f1": df_sorted.head(k).reset_index(drop=True),
        "best_f1": df_sorted.tail(k).iloc[::-1].reset_index(drop=True),
    }


def print_threshold_sweep_report(
    sweep_rows: list[dict[str, Any]],
    best_threshold: float,
) -> None:
    print("=== Threshold sweep (holdout) ===")
    for r in sweep_rows:
        mark = "  <- best (macro F1, tie-break micro)" if r["threshold"] == best_threshold else ""
        print(
            f"  t={r['threshold']:.2f}  micro_f1={r['micro_f1']:.4f}  macro_f1={r['macro_f1']:.4f}{mark}"
        )


def print_top_bottom_summary(
    y_test: pd.DataFrame,
    y_pred: np.ndarray,
    label_cols: list[str],
    k: int = 10,
) -> None:
    summ = summarize_top_bottom_labels(y_test, y_pred, label_cols, k=k)
    print("\n=== Worst labels by F1 (holdout) ===")
    print(summ["worst_f1"].to_string(index=False))
    print("\n=== Best labels by F1 (holdout) ===")
    print(summ["best_f1"].to_string(index=False))


def save_evaluation_artifacts(
    metrics: dict[str, Any],
    y_test: pd.DataFrame,
    y_pred: np.ndarray,
    label_cols: list[str],
) -> dict[str, Path]:
    """Write emotion_metrics.json, emotion_per_label_metrics.csv, emotion_label_order.json."""
    return {
        "metrics_json": save_emotion_metrics_json(metrics),
        "per_label_csv": save_per_label_metrics_csv(y_test, y_pred, label_cols),
        "label_order_json": save_label_order(label_cols),
    }


def evaluate_holdout_from_arrays(
    y_test: pd.DataFrame,
    pred_probs: np.ndarray,
    label_cols: list[str],
    *,
    sweep_thresholds: tuple[float, ...] = DEFAULT_THRESHOLD_SWEEP,
    n_train: int | None = None,
    extra_metrics: dict[str, Any] | None = None,
    print_reports: bool = True,
    top_bottom_k: int = 10,
) -> dict[str, Any]:
    """
    Core evaluation: sweep thresholds, pick best, global + per-label metrics, save standard files.

    `metrics` written to disk merges `extra_metrics` (e.g. training config, ablations).
    """
    sweep_rows, best_threshold, y_pred = run_threshold_sweep_and_predict(
        y_test, pred_probs, sweep_thresholds
    )
    micro_f1, macro_f1 = global_f1_scores(y_test, y_pred)

    base: dict[str, Any] = {
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "prediction": {
            "method": "predict_proba_threshold_sweep",
            "best_threshold": best_threshold,
            "threshold_sweep": sweep_rows,
            "threshold_selection": {
                "primary_metric": "macro_f1",
                "tie_break_metric": "micro_f1",
            },
        },
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "n_test": int(len(y_test)),
        "n_labels": int(len(label_cols)),
    }
    if n_train is not None:
        base["n_train"] = int(n_train)

    metrics = {**base, **(extra_metrics or {})}

    paths = save_evaluation_artifacts(metrics, y_test, y_pred, label_cols)

    if print_reports:
        print_threshold_sweep_report(sweep_rows, best_threshold)
        print("\n=== Holdout (best threshold) ===")
        print("Best threshold:", best_threshold)
        print("Micro F1:", micro_f1)
        print("Macro F1:", macro_f1)
        print(classification_report(y_test, y_pred, zero_division=0))
        print_top_bottom_summary(y_test, y_pred, label_cols, k=top_bottom_k)

    return {
        "metrics": metrics,
        "y_pred": y_pred,
        "best_threshold": best_threshold,
        "sweep_rows": sweep_rows,
        "paths": paths,
    }


def run_standalone_evaluation(
    test_size: float = 0.2,
    random_state: int = 42,
    sweep_thresholds: tuple[float, ...] = DEFAULT_THRESHOLD_SWEEP,
    pipeline_path: Path | None = None,
    top_bottom_k: int = 10,
) -> dict[str, Any]:
    """
    Load saved pipeline + interim data, reproduce holdout split, evaluate, save metrics files.

    Same split as training when `test_size` and `random_state` match `train()`.
    """
    pipeline = load_emotion_pipeline(pipeline_path)
    X, y = load_goemotions_interim()
    label_cols = list(y.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X["clean_text"], y, test_size=test_size, random_state=random_state
    )
    pred_probs = pipeline.predict_proba(X_test)

    extra = {
        "evaluation_mode": "standalone_from_saved_pipeline",
        "test_size": test_size,
        "random_state": random_state,
    }

    out = evaluate_holdout_from_arrays(
        y_test,
        pred_probs,
        label_cols,
        sweep_thresholds=sweep_thresholds,
        n_train=len(X_train),
        extra_metrics=extra,
        print_reports=True,
        top_bottom_k=top_bottom_k,
    )
    out["X_test"] = X_test
    out["y_test"] = y_test
    return out


if __name__ == "__main__":
    run_standalone_evaluation()
