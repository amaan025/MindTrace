import pandas as pd
from pathlib import Path
from src.preprocessing.text_cleaning import clean_text

BASE_DIR = Path(__file__).resolve().parents[2]


def load_goemotions():
    path = BASE_DIR / "data" / "raw" / "goemotions" / "go_emotions_dataset.csv"
    df = pd.read_csv(path)
    return df


def preprocess_goemotions(df: pd.DataFrame):

    # Drop unclear examples
    df = df[df["example_very_unclear"] == False].copy()

    # Clean text (avoid NaN / empty documents for vectorizers)
    df["clean_text"] = df["text"].fillna("").astype(str).apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].copy()

    # Identify label columns (exclude derived columns)
    meta_cols = ["id", "text", "example_very_unclear", "clean_text"]
    label_cols = [col for col in df.columns if col not in meta_cols]

    X = df["clean_text"]
    y = df[label_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    return X, y, label_cols


def save_interim(X, y):
    out = BASE_DIR / "data" / "interim" / "goemotions"
    out.mkdir(parents=True, exist_ok=True)
    X.to_csv(out / "X_text.csv", index=False)
    y.to_csv(out / "y_labels.csv", index=False)
