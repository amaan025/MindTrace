"""Emotion features from the trained GoEmotions pipeline: probs, families, distress index."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.preprocessing.text_cleaning import clean_text
from src.scoring.emotional_distress_score import build_emotion_profile

BASE_DIR = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def _load_label_order() -> tuple[str, ...]:
    """Column order must match the trained OvR estimators."""
    order_path = BASE_DIR / "outputs" / "metrics" / "emotion_label_order.json"
    if order_path.is_file():
        import json

        with open(order_path, encoding="utf-8") as f:
            return tuple(json.load(f))
    y = pd.read_csv(BASE_DIR / "data" / "interim" / "goemotions" / "y_labels.csv", nrows=0)
    return tuple(y.columns)


@lru_cache(maxsize=1)
def load_emotion_pipeline():
    path = BASE_DIR / "outputs" / "models" / "emotion_pipeline.pkl"
    return joblib.load(path)


def _probs_matrix(pipeline, texts: list[str]) -> np.ndarray:
    return pipeline.predict_proba(texts)


def emotion_features_for_text(text: str) -> dict[str, Any]:
    """
    One document: cleaned text → per-label probabilities, family scores, distress index.

    Example keys include ``sadness_prob``, ``fear_prob``, ``distress_negative_score``,
    ``final_emotional_distress_score``, etc.
    """
    return emotion_features_for_texts([text])[0]


def emotion_features_for_texts(texts: list[str]) -> list[dict[str, Any]]:
    """Batch of raw texts; applies ``clean_text`` then the saved pipeline."""
    pipeline = load_emotion_pipeline()
    labels = _load_label_order()
    cleaned = [clean_text(t) for t in texts]
    probs = _probs_matrix(pipeline, cleaned)

    out: list[dict[str, Any]] = []
    for row in probs:
        label_probs = {labels[i]: float(row[i]) for i in range(len(labels))}
        profile = build_emotion_profile(label_probs)

        row_dict: dict[str, Any] = {
            f"{lab}_prob": label_probs[lab] for lab in labels
        }
        row_dict.update(profile)
        row_dict["label_probs"] = label_probs
        out.append(row_dict)

    return out


def emotion_features_dataframe(texts: list[str]) -> pd.DataFrame:
    """Tabular features for downstream fusion (one row per text)."""
    rows = emotion_features_for_texts(texts)
    # Flatten: drop nested dict
    flat = []
    for r in rows:
        r = {k: v for k, v in r.items() if k != "label_probs"}
        flat.append(r)
    return pd.DataFrame(flat)
