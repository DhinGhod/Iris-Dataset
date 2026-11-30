"""Vercel serverless Flask entry point for the Iris classification app."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, jsonify, render_template, request

# Ensure project root is in sys.path so iris_pipeline and artifacts can be found
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from iris_pipeline import load_artifacts

# Look for templates in api/templates or root templates
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
if not TEMPLATES_DIR.exists():
    TEMPLATES_DIR = BASE_DIR / "templates"

app = Flask(__name__, template_folder=str(TEMPLATES_DIR))

MODEL_BUNDLE, METRICS_DATA = load_artifacts()


def _parse_features(payload: dict[str, Any]) -> tuple[list[float], str | None]:
    """Validate and extract the 4 Iris feature values from JSON payload."""
    keys = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    values: list[float] = []
    for key in keys:
        if key not in payload:
            return [], f"Missing required field: '{key}'"
        try:
            val = float(payload[key])
        except (TypeError, ValueError):
            return [], f"Invalid numeric value for '{key}'"
        if not math.isfinite(val) or val <= 0 or val > 20:
            return [], f"Field '{key}' must be a finite number between 0 and 20 cm"
        values.append(val)
    return values, None


@app.route("/")
@app.route("/api/index")
@app.route("/api/index/")
def index() -> str:
    """Render the interactive Iris classification and metrics dashboard."""
    return render_template(
        "index.html",
        metrics_data=METRICS_DATA,
        selected_model=METRICS_DATA["selected_model"],
    )


@app.route("/health")
@app.route("/api/health")
@app.route("/api/index/health")
def health():
    """Return service health and selected model metadata."""
    return jsonify(
        {
            "status": "ok",
            "selected_model": MODEL_BUNDLE["selected_model_name"],
            "available_models": list(MODEL_BUNDLE["all_models"].keys()),
        }
    )


@app.route("/api/metrics")
@app.route("/api/index/api/metrics")
@app.route("/metrics")
def get_metrics():
    """Return full evaluation metrics, optionally filtered to a specific model."""
    model_name = request.args.get("model")
    if model_name:
        all_models = METRICS_DATA.get("all_models_metrics", {})
        if model_name not in all_models:
            return jsonify({"error": f"Unknown model '{model_name}'"}), 404
        return jsonify(
            {
                "model": model_name,
                "dataset": METRICS_DATA["dataset"],
                **all_models[model_name],
            }
        )
    return jsonify(METRICS_DATA)


@app.route("/api/predict", methods=["POST"])
@app.route("/api/index/api/predict", methods=["POST"])
@app.route("/predict", methods=["POST"])
def predict():
    """Predict Iris species and class probabilities for a 4-feature sample."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object"}), 400

    features, error = _parse_features(payload)
    if error:
        return jsonify({"error": error}), 400

    model_name = payload.get("model") or MODEL_BUNDLE["selected_model_name"]
    all_models = MODEL_BUNDLE["all_models"]
    if model_name not in all_models:
        return jsonify({"error": f"Unknown model '{model_name}'"}), 400

    model = all_models[model_name]
    class_names = MODEL_BUNDLE["class_names"]
    sample = np.array([features], dtype=float)

    pred_idx = int(model.predict(sample)[0])
    proba = model.predict_proba(sample)[0]

    probabilities = {
        cls_name: round(float(prob), 6)
        for cls_name, prob in zip(class_names, proba)
    }

    return jsonify(
        {
            "model": model_name,
            "predicted_class": class_names[pred_idx],
            "predicted_index": pred_idx,
            "confidence": round(float(proba[pred_idx]), 6),
            "probabilities": probabilities,
            "input": {
                "sepal_length": features[0],
                "sepal_width": features[1],
                "petal_length": features[2],
                "petal_width": features[3],
            },
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
