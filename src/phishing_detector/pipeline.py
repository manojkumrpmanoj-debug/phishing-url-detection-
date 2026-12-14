"""Five-step Machine Learning Pipeline for Phishing URL Detection.

Pipeline stages:
1. Collect: Load labelled safe and phishing URLs (UCI PhiUSIIL or starter CSV).
2. Extract: Convert each URL into numeric structural features.
3. Split: 80% training, 20% testing, stratified by class.
4. Train: Fit and compare 4 classifiers (Logistic Regression, Decision Tree,
   Random Forest, and Gradient Boosting).
5. Evaluate: Compute Confusion Matrix, Accuracy, Precision, Recall, F1, and
   ROC-AUC, then persist the top-performing classifier for millisecond scoring.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .dataset import PROJECT_ROOT, DatasetInfo, load_url_dataset
from .features import FEATURE_NAMES, extract_feature_vector

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics.json"


@dataclass(frozen=True)
class ModelMetrics:
    """Evaluation metrics for a single trained classifier."""

    name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    confusion_matrix: dict[str, int]
    is_best: bool = False


def build_classifiers(random_state: int = 42) -> dict[str, BaseEstimator]:
    """Instantiate the four classifiers compared in the study."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=4,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=4,
            random_state=random_state,
        ),
    }


def extract_feature_matrix(urls: list[str]) -> np.ndarray:
    """Convert a list of raw URLs into a 2D numeric feature matrix."""
    rows = [extract_feature_vector(url) for url in urls]
    return np.asarray(rows, dtype=np.float64)


def evaluate_classifier(
    name: str,
    model: BaseEstimator,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> ModelMetrics:
    """Evaluate a fitted classifier on the held-out stratified test split."""
    y_pred = model.predict(x_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(x_test)[:, 1]
    else:
        y_prob = y_pred.astype(float)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return ModelMetrics(
        name=name,
        accuracy=round(float(accuracy_score(y_test, y_pred)), 4),
        precision=round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        f1_score=round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        roc_auc=round(float(roc_auc_score(y_test, y_prob)), 4),
        confusion_matrix={
            "true_positive": int(tp),
            "false_negative": int(fn),
            "false_positive": int(fp),
            "true_negative": int(tn),
        },
    )


def run_training_pipeline(
    dataset_path: Path | None = None,
    model_output_path: Path = DEFAULT_MODEL_PATH,
    metrics_output_path: Path = DEFAULT_METRICS_PATH,
    max_rows: int | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute the full 5-step ML pipeline and save the best model & metrics."""
    # Step 1: Collect
    df, dataset_info = load_url_dataset(dataset_path)
    if max_rows is not None and len(df) > max_rows:
        df, _ = train_test_split(
            df,
            train_size=max_rows,
            stratify=df["is_phishing"],
            random_state=random_state,
        )
        df = df.reset_index(drop=True)
        phishing_count = int(df["is_phishing"].sum())
        legit_count = len(df) - phishing_count
        dataset_info = DatasetInfo(
            source_name=f"{dataset_info.source_name} (stratified sample)",
            total_urls=len(df),
            legitimate_count=legit_count,
            phishing_count=phishing_count,
            legitimate_pct=round((legit_count / len(df)) * 100, 2),
            phishing_pct=round((phishing_count / len(df)) * 100, 2),
        )

    # Step 2: Extract
    x = extract_feature_matrix(df["url"].tolist())
    y = df["is_phishing"].to_numpy(dtype=np.int64)

    # Step 3: Split (80% training, 20% testing, stratified)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        stratify=y,
        random_state=random_state,
    )

    # Step 4 & 5: Train & Evaluate all 4 classifiers
    classifiers = build_classifiers(random_state=random_state)
    fitted_models: dict[str, BaseEstimator] = {}
    results: list[ModelMetrics] = []

    for name, clf in classifiers.items():
        clf.fit(x_train, y_train)
        fitted_models[name] = clf
        results.append(evaluate_classifier(name, clf, x_test, y_test))

    best_priority = {
        "Gradient Boosting": 4,
        "Random Forest": 3,
        "Decision Tree": 2,
        "Logistic Regression": 1,
    }
    best_metric = max(
        results,
        key=lambda m: (m.f1_score, m.roc_auc, m.accuracy, best_priority.get(m.name, 0)),
    )
    best_model = fitted_models[best_metric.name]

    annotated_results = [
        asdict(
            ModelMetrics(
                name=m.name,
                accuracy=m.accuracy,
                precision=m.precision,
                recall=m.recall,
                f1_score=m.f1_score,
                roc_auc=m.roc_auc,
                confusion_matrix=m.confusion_matrix,
                is_best=(m.name == best_metric.name),
            )
        )
        for m in results
    ]

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)

    artifact_payload = {
        "model": best_model,
        "model_name": best_metric.name,
        "feature_names": list(FEATURE_NAMES),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": asdict(dataset_info),
    }
    joblib.dump(artifact_payload, model_output_path)

    metrics_payload = {
        "trained_at": artifact_payload["trained_at"],
        "best_model": best_metric.name,
        "split": {
            "train_size": int(len(x_train)),
            "test_size": int(len(x_test)),
            "train_ratio": 0.80,
            "test_ratio": 0.20,
            "stratified": True,
        },
        "dataset": asdict(dataset_info),
        "feature_names": list(FEATURE_NAMES),
        "models": annotated_results,
    }
    metrics_output_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    return metrics_payload
