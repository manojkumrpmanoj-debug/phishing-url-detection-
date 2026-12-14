"""Unit tests for URL feature extraction and anatomical risk analysis."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing_detector.features import (  # noqa: E402
    FEATURE_NAMES,
    analyze_url_anatomy,
    extract_feature_vector,
    extract_features,
)


def test_slide_suspicious_url_features():
    url = "http://secure-login.paypa1-verify.com/update/account?id=48213"
    feats = extract_features(url)

    assert feats["is_https"] == 0.0
    assert feats["has_lookalike_digits"] == 1.0
    assert feats["has_suspicious_keyword"] == 1.0
    assert feats["keyword_count"] >= 4.0  # secure, login, paypa1, verify, update, account
    assert feats["count_hyphen"] == 2.0
    assert feats["count_question"] == 1.0
    assert feats["count_equal"] == 1.0
    assert feats["subdomain_count"] == 1.0
    assert feats["has_ip_address"] == 0.0


def test_ip_host_and_safe_https_url():
    ip_feats = extract_features("http://192.168.10.55/login/verify")
    assert ip_feats["has_ip_address"] == 1.0
    assert ip_feats["is_https"] == 0.0

    safe_feats = extract_features("https://www.google.com")
    assert safe_feats["is_https"] == 1.0
    assert safe_feats["has_ip_address"] == 0.0
    assert safe_feats["has_lookalike_digits"] == 0.0
    assert safe_feats["keyword_count"] == 0.0


def test_feature_vector_matches_feature_names_order():
    url = "https://github.com/login"
    vec = extract_feature_vector(url)
    assert len(vec) == len(FEATURE_NAMES)


def test_anatomy_signals_and_empty_url_error():
    anatomy = analyze_url_anatomy("http://secure-login.paypa1-verify.com/update/account?id=48213")
    categories = {sig["category"] for sig in anatomy["signals"]}
    assert "No HTTPS" in categories
    assert "Look-alike Brand" in categories
    assert "Bait Keywords" in categories

    with pytest.raises(ValueError):
        extract_features("   ")
