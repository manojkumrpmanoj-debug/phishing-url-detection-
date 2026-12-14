"""API and web UI smoke tests for the Flask application."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app  # noqa: E402
from phishing_detector.dataset import generate_sample_dataset  # noqa: E402
from phishing_detector.pipeline import run_training_pipeline  # noqa: E402


def test_flask_endpoints(tmp_path: Path):
    csv_path = tmp_path / "sample.csv"
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"

    generate_sample_dataset(output_path=csv_path, total_rows=200, seed=11)
    run_training_pipeline(
        dataset_path=csv_path,
        model_output_path=model_path,
        metrics_output_path=metrics_path,
    )

    flask_app = create_app(model_path=model_path, metrics_path=metrics_path)
    client = flask_app.test_client()

    home = client.get("/")
    assert home.status_code == 200
    assert b"Phishing URL Detection Using Machine Learning" in home.data

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    assert len(metrics_resp.get_json()["models"]) == 4

    analyze_resp = client.post(
        "/api/analyze",
        json={"url": "http://secure-login.paypa1-verify.com/update/account?id=48213"},
    )
    assert analyze_resp.status_code == 200
    body = analyze_resp.get_json()
    assert body["label"] == "PHISHING"
    assert "signals" in body

    bad_resp = client.post("/api/analyze", json={"url": ""})
    assert bad_resp.status_code == 400
