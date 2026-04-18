"""Grouped emotion families and emotional distress index from per-label probabilities."""

from __future__ import annotations

from typing import Any, Mapping

# GoEmotions labels → family (every label in the dataset appears exactly once).
LABEL_TO_FAMILY: dict[str, str] = {
    # Distress / negative affect
    "sadness": "distress_negative",
    "disappointment": "distress_negative",
    "grief": "distress_negative",
    "remorse": "distress_negative",
    "embarrassment": "distress_negative",
    # Anxiety
    "fear": "anxiety_tension",
    "nervousness": "anxiety_tension",
    # Anger / irritation
    "anger": "anger_irritability",
    "annoyance": "anger_irritability",
    "disapproval": "anger_irritability",
    "disgust": "anger_irritability",
    # Positive affect (broad)
    "joy": "positive_affect",
    "amusement": "positive_affect",
    "approval": "positive_affect",
    "optimism": "positive_affect",
    "gratitude": "positive_affect",
    "love": "positive_affect",
    "admiration": "positive_affect",
    "caring": "positive_affect",
    "excitement": "positive_affect",
    "pride": "positive_affect",
    "relief": "positive_affect",
    "desire": "positive_affect",
    # Surprise / cognitive
    "realization": "surprise_cognitive",
    "surprise": "surprise_cognitive",
    "curiosity": "surprise_cognitive",
    "confusion": "surprise_cognitive",
    # Neutral (single label)
    "neutral": "neutral",
}

FAMILY_KEYS = (
    "distress_negative",
    "anxiety_tension",
    "anger_irritability",
    "positive_affect",
    "surprise_cognitive",
    "neutral",
)


def family_scores_from_label_probs(
    label_probs: Mapping[str, float],
) -> dict[str, float]:
    """
    Aggregate per-label probabilities into family scores using the **mean** probability
    of labels in that family (stable vs. a single spiky rare label).
    """
    sums: dict[str, float] = {k: 0.0 for k in FAMILY_KEYS}
    counts: dict[str, int] = {k: 0 for k in FAMILY_KEYS}

    for label, p in label_probs.items():
        fam = LABEL_TO_FAMILY.get(label)
        if fam is None:
            continue
        sums[fam] += float(p)
        counts[fam] += 1

    out = {}
    for k in FAMILY_KEYS:
        c = counts[k]
        out[k] = (sums[k] / c) if c else 0.0
    return out


def final_emotional_distress_score(family: Mapping[str, float]) -> float:
    """
    Single scalar in [0, 1]: higher = more distress-oriented vs. positive/resilient signal.

    Combines distress-related families and down-weights by positive_affect.
    """
    d_neg = float(family.get("distress_negative", 0.0))
    anx = float(family.get("anxiety_tension", 0.0))
    anger = float(family.get("anger_irritability", 0.0))
    pos = float(family.get("positive_affect", 0.0))

    raw = (d_neg + anx + anger) / 3.0
    # Dampen distress when strong positive affect is present
    dampened = raw * (1.0 - 0.45 * pos)
    return float(max(0.0, min(1.0, dampened)))


def build_emotion_profile(
    label_probs: Mapping[str, float],
) -> dict[str, Any]:
    """Label probabilities → family scores + final distress index."""
    fam = family_scores_from_label_probs(label_probs)
    return {
        **{f"{k}_score": fam[k] for k in FAMILY_KEYS},
        "family_scores": fam,
        "final_emotional_distress_score": final_emotional_distress_score(fam),
    }
