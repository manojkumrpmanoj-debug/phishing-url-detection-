"""Phishing URL Detection Using Machine Learning.

Author: MANOJ KUMAR P (Reg. No: 2023BCSE07AED387)
"""

from .features import FEATURE_NAMES, analyze_url_anatomy, extract_features
from .predict import PhishingPredictor, PredictionResult

__all__ = [
    "FEATURE_NAMES",
    "PhishingPredictor",
    "PredictionResult",
    "analyze_url_anatomy",
    "extract_features",
]
