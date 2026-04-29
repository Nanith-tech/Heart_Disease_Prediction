from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
]

TARGET_COLUMN_CANDIDATES = ["target", "output", "num", "HeartDisease", "heart_disease"]


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Put a heart disease CSV there first."
        )

    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def standardize_target(series: pd.Series) -> pd.Series:
    y = series.copy()
    if y.dtype == object:
        y = y.astype(str).str.strip()
        y = y.replace({"0": 0, "1": 1, "No": 0, "Yes": 1, "yes": 1, "no": 0})
        y = pd.to_numeric(y, errors="coerce")
    if y.dropna().nunique() > 2:
        y = (y > 0).astype(int)
    return y.astype(int)


def prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = df.copy()

    target_col = None
    for candidate in TARGET_COLUMN_CANDIDATES:
        if candidate in df.columns:
            target_col = candidate
            break
    if target_col is None:
        raise ValueError(
            f"Target column not found. Expected one of: {TARGET_COLUMN_CANDIDATES}"
        )

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(missing)
            + ".\nUse the standard heart disease CSV schema."
        )

    X = df[FEATURE_COLUMNS].copy()
    y = standardize_target(df[target_col])

    valid = y.notna()
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)
    return X, y


def build_pipelines() -> dict[str, Pipeline]:
    numeric_features = FEATURE_COLUMNS

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        ],
        remainder="drop",
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, solver="liblinear"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            max_depth=None,
            min_samples_split=2,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=9, weights="distance"),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
            max_depth=6,
            min_samples_leaf=8,
        ),
    }

    pipelines = {}
    for name, model in models.items():
        pipelines[name] = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", model),
            ]
        )
    return pipelines


def evaluate_models(X: pd.DataFrame, y: pd.Series) -> tuple[str, dict, Pipeline]:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipelines = build_pipelines()
    results = {}
    best_name = None
    best_score = -1.0
    best_model = None

    for name, pipe in pipelines.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        metrics = {
            "cv_accuracy_mean": float(np.mean(cv_scores)),
            "cv_accuracy_std": float(np.std(cv_scores)),
            "test_accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(
                y_test, pred, zero_division=0, output_dict=True
            ),
        }
        results[name] = metrics

        score = metrics["cv_accuracy_mean"]
        if score > best_score:
            best_score = score
            best_name = name
            best_model = pipe

    return best_name, results, best_model


def train_and_save(csv_path: str | Path, model_dir: str | Path = "artifacts") -> dict:
    df = load_dataset(csv_path)
    X, y = prepare_data(df)
    best_name, results, best_model = evaluate_models(X, y)

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "heart_model.joblib"

    bundle = {
        "model": best_model,
        "feature_columns": FEATURE_COLUMNS,
        "best_model_name": best_name,
        "metrics": results,
    }
    joblib.dump(bundle, model_path)
    return {
        "model_path": str(model_path),
        "best_model_name": best_name,
        "metrics": results,
        "rows_used": int(len(df)),
        "feature_columns": FEATURE_COLUMNS,
    }


def load_bundle(model_path: str | Path):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found at {path}. Train the model first using train_model.py"
        )
    return joblib.load(path)


def predict(bundle, row: dict) -> tuple[int, float]:
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]
    df = pd.DataFrame([row], columns=feature_columns)
    proba = model.predict_proba(df)[0][1] if hasattr(model, "predict_proba") else None
    pred = int(model.predict(df)[0])
    confidence = float(proba) if proba is not None else 0.0
    return pred, confidence
