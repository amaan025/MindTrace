"""Reddit text-risk features: depression probability vs learned threshold."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from src.preprocessing.text_cleaning import clean_text

BASE_DIR = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_text_risk_pipeline():
    path = BASE_DIR / "outputs" / "models" / "reddit_text_risk_pipeline.pkl"
    return joblib.load(path)


@lru_cache(maxsize=1)
def load_best_threshold() -> float:
    path = BASE_DIR / "outputs" / "metrics" / "reddit_text_risk_metrics.json"
    with open(path, encoding="utf-8") as f:
        metrics = json.load(f)
    return float(metrics["prediction"]["best_threshold"])


def text_risk_features_for_text(text: str) -> dict[str, Any]:
    pipeline = load_text_risk_pipeline()
    threshold = load_best_threshold()

    cleaned = clean_text(text)
    prob = float(pipeline.predict_proba([cleaned])[0, 1])
    label = int(prob >= threshold)

    return {
        "depression_probability": prob,
        "text_risk_label": label,
        "threshold_used": threshold,
    }


def text_risk_features_for_texts(texts: list[str]) -> list[dict[str, Any]]:
    if not texts:
        return []
    pipeline = load_text_risk_pipeline()
    threshold = load_best_threshold()
    cleaned = [clean_text(t) for t in texts]
    probs = pipeline.predict_proba(cleaned)[:, 1]
    return [
        {
            "depression_probability": float(p),
            "text_risk_label": int(p >= threshold),
            "threshold_used": threshold,
        }
        for p in probs
    ]
