"""
predict.py
Task 5: Prediction on New Patient Sample
- Load best model, scaler, PCA
- Predict class and probability for a given patient
"""

import os
import sys
import json
import numpy as np
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

FEATURE_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs",
                "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

# Task sample patient
SAMPLE_PATIENT = {
    "age": 55,
    "sex": 1,
    "cp": 2,
    "trestbps": 140,
    "chol": 250,
    "fbs": 0,
    "restecg": 1,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 1.5,
    "slope": 1,   # assumed average
    "ca": 0,       # assumed average
    "thal": 2,    # assumed average
}


def predict_patient(patient_data: dict, model_key: str = "rf"):
    """
    Predict heart disease for a patient.
    model_key: 'lr', 'rf', 'knn'
    Returns dict with predicted_class, probability, risk_level, risk_score
    """
    # Load artifacts
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    model  = joblib.load(os.path.join(MODELS_DIR, f"{model_key}_model.pkl"))

    # Build feature vector (order must match FEATURE_COLS)
    features = np.array([[patient_data[col] for col in FEATURE_COLS]], dtype=float)

    # Scale
    features_scaled = scaler.transform(features)

    # Predict
    pred_class = int(model.predict(features_scaled)[0])
    prob       = float(model.predict_proba(features_scaled)[0][1])

    # Risk level
    if prob < 0.30:
        risk_level = "Low"
        risk_color = "success"
    elif prob < 0.60:
        risk_level = "Moderate"
        risk_color = "warning"
    elif prob < 0.80:
        risk_level = "High"
        risk_color = "danger"
    else:
        risk_level = "Critical"
        risk_color = "dark"

    result = {
        "predicted_class": pred_class,
        "predicted_label": "Heart Disease Detected" if pred_class == 1 else "No Heart Disease",
        "probability_score": round(prob, 4),
        "probability_pct": round(prob * 100, 2),
        "risk_level": risk_level,
        "risk_color": risk_color,
        "model_used": model_key,
        "input_features": patient_data,
    }
    return result


def predict_all_models(patient_data: dict):
    """Predict using all three models and return comparison."""
    results = {}
    for key in ["lr", "rf", "knn"]:
        results[key] = predict_patient(patient_data, model_key=key)
    return results


def run_sample_prediction():
    """Run the task sample prediction and save output."""
    print("=" * 60)
    print("TASK 5: PREDICTION ON NEW PATIENT SAMPLE")
    print("=" * 60)
    print("Patient Input:")
    for k, v in SAMPLE_PATIENT.items():
        print(f"  {k:20s}: {v}")
    print()

    all_results = predict_all_models(SAMPLE_PATIENT)

    for model_name, r in all_results.items():
        label_map = {"lr": "Logistic Regression", "rf": "Random Forest", "knn": "KNN"}
        print(f"[{label_map[model_name]}]")
        print(f"  Predicted Class  : {r['predicted_class']} ({r['predicted_label']})")
        print(f"  Probability Score: {r['probability_pct']:.2f}%")
        print(f"  Risk Level       : {r['risk_level']}")
        print()

    with open(os.path.join(OUTPUTS_DIR, "prediction_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    print("Prediction saved: outputs/prediction_results.json")
    return all_results


if __name__ == "__main__":
    run_sample_prediction()