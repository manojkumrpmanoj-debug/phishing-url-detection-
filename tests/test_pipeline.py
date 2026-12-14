"""Integration tests for dataset loading, 4-classifier pipeline, and prediction."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing_detector.dataset import generate_sample_dataset, load_url_dataset  # noqa: E402
from phishing_detector.pipeline import run_training_pipeline  # noqa: E402
from phishing_detector.predict import PhishingPredictor  # noqa: E402


def test_full_pipeline_and_prediction(tmp_path: Path):
    csv_path = tmp_path / "sample.csv"
    model_path = tmp_path / "best_model.joblib"
    metrics_path = tmp_path / "metrics.json"

    generate_sample_dataset(output_path=csv_path, total_rows=300, seed=7)
    df, info = load_url_dataset(csv_path)
    assert info.total_urls == 300
    assert set(df["is_phishing"].unique()) == {0, 1}

    metrics = run_training_pipeline(
        dataset_path=csv_path,
        model_output_path=model_path,
        metrics_output_path=metrics_path,
    )

    assert model_path.exists()
    assert metrics_path.exists()
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    model_names = [m["name"] for m in saved["models"]]
    assert model_names == [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
    ]
    assert sum(1 for m in saved["models"] if m["is_best"]) == 1
    assert metrics["split"]["train_size"] + metrics["split"]["test_size"] == 300

    predictor = PhishingPredictor(model_path=model_path, auto_train=False)
    phish_res = predictor.predict("http://secure-login.paypa1-verify.com/update/account?id=48213")
    safe_res = predictor.predict("https://www.google.com")

    assert phish_res.label == "PHISHING"
    assert phish_res.phishing_probability > 0.5
    assert safe_res.label == "SAFE"
    assert safe_res.safe_probability > 0.5
    assert phish_res.latency_ms < 500.0
