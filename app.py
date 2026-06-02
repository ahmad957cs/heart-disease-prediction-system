"""
app.py — Heart Disease Intelligence Platform
Flask backend serving all pages and API endpoints.
"""

import os
import sys
import json
import numpy as np
import joblib

from flask import Flask, render_template, jsonify, request, send_from_directory

# ── Path setup ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "ml"))

MODELS_DIR  = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

app = Flask(__name__)

# ─────────────────────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────────────────────

def load_json(filename):
    path = os.path.join(OUTPUTS_DIR, filename)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def models_ready():
    return all(
        os.path.exists(os.path.join(MODELS_DIR, f))
        for f in ["scaler.pkl", "pca.pkl", "lr_model.pkl", "rf_model.pkl", "knn_model.pkl"]
    )


# ─────────────────────────────────────────────────────────────
# Pages
# ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/pca")
def pca_page():
    return render_template("pca.html")


@app.route("/models")
def models_page():
    return render_template("models.html")


@app.route("/prediction")
def prediction_page():
    return render_template("prediction.html")


@app.route("/report")
def report_page():
    return render_template("report.html")


# ─────────────────────────────────────────────────────────────
# API: initialise (train everything from scratch)
# ─────────────────────────────────────────────────────────────

@app.route("/api/initialize", methods=["POST"])
def api_initialize():
    """Train all models end-to-end. Called on first launch."""
    try:
        from preprocessing import run_preprocessing
        from pca_analysis   import run_pca
        from train_models   import train_all
        from evaluate       import run_evaluation
        from predict        import run_sample_prediction

        X_train, X_test, y_train, y_test, feature_cols, _, _ = run_preprocessing()
        X_train_pca, X_test_pca, pca, _                      = run_pca(X_train, X_test)
        models, models_pca, _                                 = train_all(
            X_train, X_test, y_train, y_test, X_train_pca, X_test_pca
        )
        run_evaluation(models, models_pca, X_test, X_test_pca, y_test)
        run_sample_prediction()

        return jsonify({"status": "ok", "message": "All models trained successfully."})
    except Exception as e:
        import traceback
        return jsonify({"status": "error", "message": str(e), "trace": traceback.format_exc()}), 500


# ─────────────────────────────────────────────────────────────
# API: data endpoints
# ─────────────────────────────────────────────────────────────

@app.route("/api/preprocessing")
def api_preprocessing():
    data = load_json("preprocessing_report.json")
    return jsonify(data)


@app.route("/api/pca")
def api_pca():
    data = load_json("pca_report.json")
    return jsonify(data)


@app.route("/api/evaluation")
def api_evaluation():
    data = load_json("evaluation_results.json")
    return jsonify(data)


@app.route("/api/training_info")
def api_training_info():
    data = load_json("training_info.json")
    return jsonify(data)


@app.route("/api/prediction_sample")
def api_prediction_sample():
    data = load_json("prediction_results.json")
    return jsonify(data)


@app.route("/api/status")
def api_status():
    ready = models_ready()
    return jsonify({
        "models_ready": ready,
        "outputs": {f: os.path.exists(os.path.join(OUTPUTS_DIR, f))
                    for f in ["preprocessing_report.json", "pca_report.json",
                              "evaluation_results.json", "prediction_results.json"]}
    })


# ─────────────────────────────────────────────────────────────
# API: live prediction
# ─────────────────────────────────────────────────────────────

FEATURE_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs",
                "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        if not models_ready():
            return jsonify({"error": "Models not trained yet. Please initialise first."}), 503

        data = request.get_json(force=True)
        model_key = data.get("model", "rf")

        scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
        model  = joblib.load(os.path.join(MODELS_DIR, f"{model_key}_model.pkl"))

        patient = {col: float(data.get(col, 0)) for col in FEATURE_COLS}
        features = np.array([[patient[col] for col in FEATURE_COLS]])
        features_scaled = scaler.transform(features)

        pred_class = int(model.predict(features_scaled)[0])
        prob       = float(model.predict_proba(features_scaled)[0][1])

        if prob < 0.30:
            risk_level, risk_color = "Low", "success"
        elif prob < 0.60:
            risk_level, risk_color = "Moderate", "warning"
        elif prob < 0.80:
            risk_level, risk_color = "High", "danger"
        else:
            risk_level, risk_color = "Critical", "dark"

        return jsonify({
            "predicted_class": pred_class,
            "predicted_label": "Heart Disease Detected" if pred_class == 1 else "No Heart Disease",
            "probability_score": round(prob, 4),
            "probability_pct": round(prob * 100, 2),
            "risk_level": risk_level,
            "risk_color": risk_color,
            "model_used": model_key,
        })
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


# ─────────────────────────────────────────────────────────────
# Static output files
# ─────────────────────────────────────────────────────────────

@app.route("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(OUTPUTS_DIR, filename)


# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(MODELS_DIR,  exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    print("Starting Heart Disease Intelligence Platform ...")
    print("Open http://127.0.0.1:5000 in your browser.")
    app.run(debug=True, port=5000)