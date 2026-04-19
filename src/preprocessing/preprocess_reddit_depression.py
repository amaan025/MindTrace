from pathlib import Path

import pandas as pd

from src.preprocessing.text_cleaning import clean_text

BASE_DIR = Path(__file__).resolve().parents[2]


def load_reddit() -> pd.DataFrame:
    path = BASE_DIR / "data" / "raw" / "reddit_depression" / "reddit_depression_dataset.csv"
    return pd.read_csv(path, low_memory=False)


def preprocess_reddit(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    df = df.copy()
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    if "text" not in df.columns:
        df["text"] = (
            df["title"].fillna("").astype(str)
            + " "
            + df["body"].fillna("").astype(str)
        )

    df = df.dropna(subset=["text", "label"]).copy()

    df["clean_text"] = df["text"].fillna("").astype(str).apply(clean_text)
    df = df[df["clean_text"].str.len() > 0].copy()

    y = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    X = df["clean_text"]

    return X, y


def save_interim(X: pd.Series, y: pd.Series) -> None:
    out = BASE_DIR / "data" / "interim" / "reddit_depression"
    out.mkdir(parents=True, exist_ok=True)

    X.to_csv(out / "X_text.csv", index=False)
    y.to_csv(out / "y_labels.csv", index=False)
