"""
preprocessing.py
Task 1: Data Exploration and Preprocessing
- Load dataset, display shape/dtypes, missing values, stats, train-test split, feature scaling
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "heart.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def load_and_explore():
    """Load dataset and generate exploration report."""
    df = pd.read_csv(DATA_PATH)

    # Shape
    shape = {"rows": int(df.shape[0]), "cols": int(df.shape[1])}

    # Data types
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # Missing values
    missing = {col: int(v) for col, v in df.isnull().sum().items()}
    missing_pct = {col: round(float(v / df.shape[0] * 100), 2) for col, v in df.isnull().sum().items()}

    # Descriptive statistics
    desc = df.describe().round(4).to_dict()
    # Convert to JSON-serialisable types
    desc_clean = {}
    for stat, cols in desc.items():
        desc_clean[stat] = {col: round(float(v), 4) for col, v in cols.items()}

    # Target distribution
    target_dist = df["target"].value_counts().to_dict()
    target_dist = {int(k): int(v) for k, v in target_dist.items()}

    # Column list with types
    columns = [{"name": col, "dtype": str(df[col].dtype)} for col in df.columns]

    report = {
        "shape": shape,
        "columns": columns,
        "dtypes": dtypes,
        "missing_values": missing,
        "missing_pct": missing_pct,
        "total_missing": int(df.isnull().sum().sum()),
        "descriptive_stats": desc_clean,
        "target_distribution": target_dist,
    }

    return df, report


def preprocess(df):
    """Split and scale the dataset. Save scaler."""
    FEATURE_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs",
                    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
    TARGET_COL = "target"

    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    # 80:20 split, stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save scaler
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    split_info = {
        "train_size": int(X_train.shape[0]),
        "test_size": int(X_test.shape[0]),
        "train_ratio": 0.8,
        "test_ratio": 0.2,
        "feature_columns": FEATURE_COLS,
        "target_column": TARGET_COL,
        "n_features": len(FEATURE_COLS),
    }

    return X_train_scaled, X_test_scaled, y_train, y_test, split_info, FEATURE_COLS


def run_preprocessing():
    df, exploration_report = load_and_explore()
    X_train, X_test, y_train, y_test, split_info, feature_cols = preprocess(df)

    # Save outputs
    result = {**exploration_report, "split_info": split_info}
    with open(os.path.join(OUTPUTS_DIR, "preprocessing_report.json"), "w") as f:
        json.dump(result, f, indent=2)

    print("=" * 60)
    print("TASK 1: DATA EXPLORATION & PREPROCESSING")
    print("=" * 60)
    print(f"Dataset Shape     : {exploration_report['shape']['rows']} rows × {exploration_report['shape']['cols']} cols")
    print(f"Total Missing     : {exploration_report['total_missing']}")
    print(f"Train Samples     : {split_info['train_size']}")
    print(f"Test  Samples     : {split_info['test_size']}")
    print(f"Features          : {split_info['n_features']}")
    print(f"Scaler saved      : models/scaler.pkl")
    print(f"Report saved      : outputs/preprocessing_report.json")

    return X_train, X_test, y_train, y_test, feature_cols, exploration_report, split_info


if __name__ == "__main__":
    run_preprocessing()