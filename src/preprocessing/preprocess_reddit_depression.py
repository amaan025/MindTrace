import pandas as pd
from pathlib import Path
from src.preprocessing.text_cleaning import clean_text

BASE_DIR = Path(__file__).resolve().parents[2]


def load_reddit():
    path = BASE_DIR / "data" / "raw" / "reddit_depression" / "reddit_depression_dataset.csv"
    df = pd.read_csv(path)
    return df


def preprocess_reddit(df: pd.DataFrame):

    # Drop nulls
    df = df.dropna(subset=["text", "label"]).copy()

    # Clean text (avoid NaN / empty documents for vectorizers)
    df["clean_text"] = df["text"].fillna("").astype(str).apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].copy()

    X = df["clean_text"]
    y = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)

    return X, y


def save_interim(X, y):
    out = BASE_DIR / "data" / "interim" / "reddit_depression"
    out.mkdir(parents=True, exist_ok=True)
    X.to_csv(out / "X_text.csv", index=False)
    y.to_csv(out / "y_labels.csv", index=False)
