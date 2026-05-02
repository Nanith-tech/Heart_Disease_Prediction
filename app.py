from __future__ import annotations

from pathlib import Path
from flask import Flask, render_template, request
from utils.feature_config import QUESTIONNAIRE, TARGET_MAP, RISK_HINTS
from model_utils import load_bundle, predict

app = Flask(__name__)

MODEL_PATH = Path("artifacts/heart_model.joblib")
bundle = None


def ensure_model():
    global bundle
    if bundle is None:
        bundle = load_bundle(MODEL_PATH)
    return bundle


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        questions=QUESTIONNAIRE,
        hints=RISK_HINTS,
        model_ready=MODEL_PATH.exists(),
    )


def map_questionnaire_to_model_features(answers: dict[str, str]) -> dict[str, float]:
    age = float(answers["age"])
    sex = int(answers["sex"])
    cp = int(answers["cp"])
    trestbps = float(answers["bp_level"])
    chol = float(answers["chol_level"])
    fbs = int(answers["fbs"])
    restecg = int(answers["ecg_symptom"])
    thalach = float(answers["activity_level"])
    exang = int(answers["exang"])

    oldpeak_map = {
        0: 1.8,
        1: 1.3,
        2: 0.8,
        3: 0.3,
    }
    slope_map = {
        0: 2,  # sharp pain with activity -> downsloping tendency
        1: 1,  # mild occasional discomfort -> flat tendency
        2: 1,  # pain unrelated to exercise -> flat tendency
        3: 0,  # no pain -> upsloping tendency
    }

    return {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak_map[cp],
        "slope": slope_map[cp],
    }


def risk_level(probability: float) -> str:
    if probability <= 0.35:
        return "Low Risk"
    if probability <= 0.70:
        return "Moderate Risk"
    return "High Risk"


@app.route("/predict", methods=["POST"])
def predict_route():
    model_bundle = ensure_model()

    answers = {}
    for question in QUESTIONNAIRE:
        key = question["name"]
        answers[key] = request.form.get(key, "").strip()

    row = map_questionnaire_to_model_features(answers)
    pred, probability = predict(model_bundle, row)
    label = TARGET_MAP.get(pred, "Unknown")
    model_name = model_bundle["best_model_name"]
    metrics = model_bundle["metrics"][model_name]
    risk = risk_level(probability)

    return render_template(
        "result.html",
        prediction=label,
        confidence=round(probability * 100, 2),
        risk_level=risk,
        answers=answers,
        model_name=model_name,
        metrics=metrics,
        all_metrics=model_bundle["metrics"],
        feature_importance=model_bundle.get("feature_importance", []),
        questions=QUESTIONNAIRE,
    )


@app.route("/health", methods=["GET"])
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


if __name__ == "__main__":
    app.run(debug=True)
