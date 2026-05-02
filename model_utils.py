from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise ImportError(
        "xgboost is required. Install dependencies from requirements.txt first."
    ) from exc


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
        raise FileNotFoundError(f"Dataset not found at {path}.")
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
    target_col = next((c for c in TARGET_COLUMN_CANDIDATES if c in df.columns), None)
    if target_col is None:
        raise ValueError(f"Target column not found. Expected one of {TARGET_COLUMN_CANDIDATES}.")

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required feature columns: {', '.join(missing)}")

    X = df[FEATURE_COLUMNS].copy()

    # Keep schema robust when larger cleaned datasets still contain string-like values.
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    y = standardize_target(df[target_col])
    valid_rows = y.notna()
    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)
    return X, y


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_features = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_features = [c for c in X.columns if c not in numeric_features]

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
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ],
        remainder="drop",
    )
    return preprocessor, numeric_features, categorical_features


def get_model_spaces(preprocessor: ColumnTransformer) -> dict[str, dict]:
    return {
        "Logistic Regression": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocess", preprocessor),
                    ("model", LogisticRegression(max_iter=3000, solver="liblinear")),
                ]
            ),
            "params": {
                "model__C": uniform(0.05, 6.0),
                "model__penalty": ["l1", "l2"],
            },
            "n_iter": 20,
        },
        "Random Forest": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocess", preprocessor),
                    ("model", RandomForestClassifier(random_state=42)),
                ]
            ),
            "params": {
                "model__n_estimators": randint(200, 700),
                "model__max_depth": [4, 6, 8, 10, None],
                "model__min_samples_split": randint(2, 16),
                "model__min_samples_leaf": randint(1, 8),
                "model__max_features": ["sqrt", "log2", None],
            },
            "n_iter": 30,
        },
        "XGBoost": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocess", preprocessor),
                    (
                        "model",
                        XGBClassifier(
                            random_state=42,
                            objective="binary:logistic",
                            eval_metric="logloss",
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "params": {
                "model__n_estimators": randint(200, 700),
                "model__max_depth": randint(3, 9),
                "model__learning_rate": uniform(0.02, 0.28),
                "model__subsample": uniform(0.6, 0.4),
                "model__colsample_bytree": uniform(0.6, 0.4),
                "model__min_child_weight": randint(1, 10),
                "model__reg_lambda": uniform(0.3, 2.7),
            },
            "n_iter": 35,
        },
    }


def _safe_predict_proba(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    pred = model.predict(X)
    return pred.astype(float)


def feature_importance_from_pipeline(pipeline: Pipeline, X_columns: list[str]) -> list[dict]:
    model = pipeline.named_steps["model"]

    # Since feature set is mostly numeric and fixed, this keeps interpretation simple.
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return []

    importance_pairs = []
    for idx, feature in enumerate(X_columns):
        if idx < len(importances):
            importance_pairs.append((feature, float(importances[idx])))

    importance_pairs.sort(key=lambda x: x[1], reverse=True)
    return [{"feature": k, "importance": v} for k, v in importance_pairs]


def evaluate_models(X: pd.DataFrame, y: pd.Series) -> tuple[str, dict, Pipeline, list[dict]]:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor, _, _ = build_preprocessor(X_train)
    model_spaces = get_model_spaces(preprocessor)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results: dict[str, dict] = {}
    best_name = ""
    best_model: Pipeline | None = None
    best_roc_auc = -1.0

    for name, cfg in model_spaces.items():
        search = RandomizedSearchCV(
            estimator=cfg["pipeline"],
            param_distributions=cfg["params"],
            n_iter=cfg["n_iter"],
            scoring="roc_auc",
            n_jobs=-1,
            cv=cv,
            refit=True,
            random_state=42,
            verbose=0,
        )
        search.fit(X_train, y_train)

        tuned_model = search.best_estimator_
        y_pred = tuned_model.predict(X_test)
        y_proba = _safe_predict_proba(tuned_model, X_test)

        metrics = {
            "cv_roc_auc_mean": float(search.best_score_),
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_proba)),
            "best_params": search.best_params_,
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(
                y_test, y_pred, zero_division=0, output_dict=True
            ),
        }
        results[name] = metrics

        score = metrics["roc_auc"]
        if score > best_roc_auc:
            best_roc_auc = score
            best_name = name
            best_model = tuned_model

    if best_model is None:
        raise RuntimeError("No model was selected during evaluation.")

    importance = feature_importance_from_pipeline(best_model, FEATURE_COLUMNS)
    return best_name, results, best_model, importance


def train_and_save(csv_path: str | Path, model_dir: str | Path = "artifacts") -> dict:
    df = load_dataset(csv_path)
    X, y = prepare_data(df)
    best_name, results, best_model, importance = evaluate_models(X, y)

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "heart_model.joblib"

    bundle = {
        "model": best_model,
        "feature_columns": FEATURE_COLUMNS,
        "best_model_name": best_name,
        "metrics": results,
        "feature_importance": importance,
    }
    joblib.dump(bundle, model_path)

    return {
        "model_path": str(model_path),
        "best_model_name": best_name,
        "metrics": results,
        "rows_used": int(len(X)),
        "feature_columns": FEATURE_COLUMNS,
        "feature_importance": importance,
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
    proba = model.predict_proba(df)[0][1] if hasattr(model, "predict_proba") else 0.0
    pred = int(proba >= 0.5)
    return pred, float(proba)

