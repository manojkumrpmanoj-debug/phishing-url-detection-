"""Fast millisecond URL scoring using the persisted trained classifier."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .features import FEATURE_NAMES, analyze_url_anatomy
from .pipeline import DEFAULT_MODEL_PATH, run_training_pipeline


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction returned for a single inspected URL."""

    url: str
    normalized_url: str
    label: str  # "SAFE" or "PHISHING"
    phishing_probability: float
    safe_probability: float
    confidence: float
    latency_ms: float
    model_name: str
    signals: list[dict[str, str]]
    features: dict[str, float]
    anatomy: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction to a JSON-compatible dictionary."""
        return asdict(self)


class PhishingPredictor:
    """Loads the saved classifier once and scores URLs in milliseconds."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, auto_train: bool = True) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            if not auto_train:
                raise FileNotFoundError(
                    f"Trained model not found at {self.model_path}. Run training first."
                )
            run_training_pipeline(model_output_path=self.model_path)

        payload = joblib.load(self.model_path)
        self.model = payload["model"]
        self.model_name: str = payload.get("model_name", "Best Classifier")
        self.feature_names: tuple[str, ...] = tuple(payload.get("feature_names", FEATURE_NAMES))

    def predict(self, url: str, threshold: float = 0.50) -> PredictionResult:
        """Classify a URL as SAFE or PHISHING with probability scores and anatomy."""
        start = time.perf_counter()
        anatomy = analyze_url_anatomy(url)
        features = anatomy["features"]
        vector = np.asarray([[features[name] for name in self.feature_names]], dtype=np.float64)

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(vector)[0]
            safe_prob = float(probs[0])
            phishing_prob = float(probs[1])
        else:
            pred = int(self.model.predict(vector)[0])
            phishing_prob = 1.0 if pred == 1 else 0.0
            safe_prob = 1.0 - phishing_prob

        label = "PHISHING" if phishing_prob >= threshold else "SAFE"
        confidence = phishing_prob if label == "PHISHING" else safe_prob
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return PredictionResult(
            url=url.strip(),
            normalized_url=anatomy["normalized_url"],
            label=label,
            phishing_probability=round(phishing_prob, 4),
            safe_probability=round(safe_prob, 4),
            confidence=round(confidence, 4),
            latency_ms=round(elapsed_ms, 3),
            model_name=self.model_name,
            signals=anatomy["signals"],
            features=features,
            anatomy={
                "scheme": anatomy["scheme"],
                "hostname": anatomy["hostname"],
                "tld": anatomy["tld"],
                "subdomains": anatomy["subdomains"],
                "path": anatomy["path"],
                "query": anatomy["query"],
                "matched_keywords": anatomy["matched_keywords"],
            },
        )
