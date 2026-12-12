"""Shared inference logic for SmartHeart (used by app.py and train.py)."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model.joblib"
SCALER_PATH = BASE / "scaler.joblib"
METRICS_PATH = BASE / "metrics.json"

FEATURES = ["Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS",
            "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope"]
SCALE_COLS = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]

# Same alphabetical codes that LabelEncoder produced in heart.ipynb
CATEGORIES = {
    "Sex": ["F", "M"],
    "ChestPainType": ["ASY", "ATA", "NAP", "TA"],
    "RestingECG": ["LVH", "Normal", "ST"],
    "ExerciseAngina": ["N", "Y"],
    "ST_Slope": ["Down", "Flat", "Up"],
}


def encode(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    x = df[FEATURES].copy()
    for col, cats in CATEGORIES.items():
        x[col] = x[col].astype(str).str.strip().map({v: i for i, v in enumerate(cats)})
    for col in FEATURES:
        if col not in CATEGORIES:
            x[col] = pd.to_numeric(x[col], errors="coerce")
    if x.isna().any().any():
        bad = x.columns[x.isna().any()].tolist()
        raise ValueError(f"Invalid or empty values in: {', '.join(bad)}")
    return x


def scale(x: pd.DataFrame, scaler) -> pd.DataFrame:
    x = x.copy()
    x[SCALE_COLS] = scaler.transform(x[SCALE_COLS].astype(float))
    return x


def artifacts_exist() -> bool:
    return MODEL_PATH.exists() and SCALER_PATH.exists()


@lru_cache(maxsize=1)
def load_artifacts():
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)


def load_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return None


def predict_proba(df: pd.DataFrame):
    """Return probability of heart disease for each row of df (raw, unencoded)."""
    model, scaler = load_artifacts()
    x = scale(encode(df), scaler)
    return model.predict_proba(x)[:, 1]


def risk_band(p: float) -> str:
    if p < 0.35:
        return "Low"
    if p < 0.65:
        return "Moderate"
    return "High"
