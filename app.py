"""Flask web application for real-time Phishing URL Detection & model metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from phishing_detector.pipeline import DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH, run_training_pipeline  # noqa: E402
from phishing_detector.predict import PhishingPredictor  # noqa: E402


def create_app(
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    predictor = PhishingPredictor(model_path=model_path, auto_train=True)

    if not metrics_path.exists():
        run_training_pipeline(model_output_path=model_path, metrics_output_path=metrics_path)
        predictor = PhishingPredictor(model_path=model_path, auto_train=False)

    app.config["PREDICTOR"] = predictor
    app.config["METRICS_PATH"] = Path(metrics_path)

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/health")
    def health() -> tuple[Any, int]:
        return jsonify({"status": "ok", "model": predictor.model_name}), 200

    @app.get("/api/metrics")
    def metrics() -> tuple[Any, int]:
        m_path: Path = app.config["METRICS_PATH"]
        if not m_path.exists():
            return jsonify({"error": "Evaluation metrics not found."}), 404
        data = json.loads(m_path.read_text(encoding="utf-8"))
        return jsonify(data), 200

    @app.post("/api/analyze")
    def analyze() -> tuple[Any, int]:
        payload = request.get_json(silent=True) or {}
        url = str(payload.get("url", "")).strip()
        if not url:
            return jsonify({"error": "Please enter a valid URL to inspect."}), 400
        try:
            result = predictor.predict(url)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result.to_dict()), 200

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=False)
