"""URL structural feature extraction and anatomical risk analysis.

Extracts numeric features directly from URL strings in milliseconds without
requiring external network requests at inference time.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    "login",
    "log-in",
    "signin",
    "sign-in",
    "verify",
    "verification",
    "secure",
    "security",
    "update",
    "account",
    "banking",
    "bank",
    "confirm",
    "password",
    "passwd",
    "credential",
    "wallet",
    "suspend",
    "suspended",
    "urgent",
    "webscr",
    "paypal",
    "paypa1",
    "appleid",
    "recover",
    "unlock",
    "billing",
    "invoice",
)

SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "tk",
        "ml",
        "ga",
        "cf",
        "gq",
        "xyz",
        "top",
        "click",
        "zip",
        "work",
        "info",
        "buzz",
        "club",
        "live",
        "online",
        "site",
        "support",
        "pw",
        "cc",
        "ru",
    }
)

COMMON_BRANDS: tuple[str, ...] = (
    "paypal",
    "google",
    "apple",
    "microsoft",
    "amazon",
    "netflix",
    "facebook",
    "instagram",
    "chase",
    "wellsfargo",
    "bankofamerica",
    "citibank",
    "dropbox",
    "linkedin",
    "github",
)

FEATURE_NAMES: tuple[str, ...] = (
    # Length features
    "url_length",
    "domain_length",
    "path_length",
    "query_length",
    # Symbols and digits
    "count_at",
    "count_hyphen",
    "count_question",
    "count_equal",
    "count_dot",
    "count_slash",
    "count_underscore",
    "count_percent",
    "count_digits",
    "digit_ratio",
    "domain_digit_count",
    "has_lookalike_digits",
    # Host details
    "is_https",
    "has_ip_address",
    "has_port",
    # TLD and subdomains
    "subdomain_count",
    "tld_length",
    "is_suspicious_tld",
    # Bait keywords
    "keyword_count",
    "has_suspicious_keyword",
)

_IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
_LEET_DOMAIN_RE = re.compile(r"[a-z]+[013457]+[a-z]*|[a-z]*[013457]+[a-z]+")


@dataclass(frozen=True)
class ParsedURL:
    """Normalized URL components for feature extraction."""

    raw_url: str
    scheme: str
    hostname: str
    port: int | None
    path: str
    query: str
    tld: str
    subdomains: tuple[str, ...]


def normalize_url(url: str) -> str:
    """Ensure a URL string has a scheme so urlparse splits host/path cleanly."""
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("URL cannot be empty.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", cleaned):
        return f"http://{cleaned}"
    return cleaned


def parse_url_components(url: str) -> ParsedURL:
    """Parse a raw URL into normalized structural components."""
    normalized = normalize_url(url)
    parsed = urlparse(normalized)
    hostname = (parsed.hostname or "").lower().rstrip(".")

    try:
        port = parsed.port
    except ValueError:
        port = None

    parts = [part for part in hostname.split(".") if part]
    if _is_ip_host(hostname):
        tld = ""
        subdomains: tuple[str, ...] = ()
    elif len(parts) >= 2:
        tld = parts[-1]
        subdomains = tuple(parts[:-2])
    else:
        tld = ""
        subdomains = ()

    return ParsedURL(
        raw_url=url.strip(),
        scheme=parsed.scheme.lower(),
        hostname=hostname,
        port=port,
        path=parsed.path or "",
        query=parsed.query or "",
        tld=tld,
        subdomains=subdomains,
    )


def _is_ip_host(hostname: str) -> bool:
    """Return True if the hostname is an IPv4 or IPv6 literal."""
    if not hostname:
        return False
    if _IPV4_RE.match(hostname):
        return True
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def _has_lookalike_brand_or_digits(hostname: str) -> bool:
    """Detect digit-letter substitution (e.g. paypa1) or brand-plus-bait domain."""
    if not hostname or _is_ip_host(hostname):
        return False
    labels = hostname.split(".")
    registrable = labels[-2] if len(labels) >= 2 else labels[0]
    if _LEET_DOMAIN_RE.search(registrable):
        return True
    # Check common leet-speak normalization against known brands
    leet_map = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t"})
    unleeted = hostname.translate(leet_map)
    for brand in COMMON_BRANDS:
        if brand in unleeted and brand not in hostname:
            return True
    return False


def _matched_keywords(url_lower: str) -> list[str]:
    """Return distinct suspicious bait keywords present in the URL."""
    return [kw for kw in SUSPICIOUS_KEYWORDS if kw in url_lower]


def extract_features(url: str) -> dict[str, float]:
    """Extract numeric structural features from a single URL string."""
    comp = parse_url_components(url)
    raw = comp.raw_url
    raw_lower = raw.lower()

    url_len = len(raw)
    domain_len = len(comp.hostname)
    path_and_query_len = len(comp.path) + (len(comp.query) + 1 if comp.query else 0)
    query_len = len(comp.query)

    digits = sum(ch.isdigit() for ch in raw)
    domain_digits = sum(ch.isdigit() for ch in comp.hostname)
    matched_kw = _matched_keywords(raw_lower)

    return {
        "url_length": float(url_len),
        "domain_length": float(domain_len),
        "path_length": float(path_and_query_len),
        "query_length": float(query_len),
        "count_at": float(raw.count("@")),
        "count_hyphen": float(raw.count("-")),
        "count_question": float(raw.count("?")),
        "count_equal": float(raw.count("=")),
        "count_dot": float(raw.count(".")),
        "count_slash": float(raw.count("/")),
        "count_underscore": float(raw.count("_")),
        "count_percent": float(raw.count("%")),
        "count_digits": float(digits),
        "digit_ratio": float(digits / url_len) if url_len else 0.0,
        "domain_digit_count": float(domain_digits),
        "has_lookalike_digits": 1.0 if _has_lookalike_brand_or_digits(comp.hostname) else 0.0,
        "is_https": 1.0 if comp.scheme == "https" else 0.0,
        "has_ip_address": 1.0 if _is_ip_host(comp.hostname) else 0.0,
        "has_port": 1.0 if comp.port is not None else 0.0,
        "subdomain_count": float(len(comp.subdomains)),
        "tld_length": float(len(comp.tld)),
        "is_suspicious_tld": 1.0 if comp.tld in SUSPICIOUS_TLDS else 0.0,
        "keyword_count": float(len(matched_kw)),
        "has_suspicious_keyword": 1.0 if matched_kw else 0.0,
    }


def extract_feature_vector(url: str) -> list[float]:
    """Return extracted features ordered strictly according to FEATURE_NAMES."""
    features = extract_features(url)
    return [features[name] for name in FEATURE_NAMES]


def analyze_url_anatomy(url: str) -> dict[str, Any]:
    """Return structured URL anatomy breakdown and human-readable risk signals."""
    comp = parse_url_components(url)
    features = extract_features(url)
    matched_kw = _matched_keywords(comp.raw_url.lower())
    signals: list[dict[str, str]] = []

    if features["is_https"] == 0.0:
        signals.append(
            {
                "category": "No HTTPS",
                "severity": "high",
                "detail": "Plain HTTP or missing TLS provides no encrypted connection.",
            }
        )
    if features["has_ip_address"] == 1.0:
        signals.append(
            {
                "category": "IP Host",
                "severity": "high",
                "detail": f"Uses raw IP address ({comp.hostname}) instead of a registered domain.",
            }
        )
    if features["has_lookalike_digits"] == 1.0:
        signals.append(
            {
                "category": "Look-alike Brand",
                "severity": "high",
                "detail": "Domain mixes letters and digits (homoglyph/typosquatting pattern).",
            }
        )
    if matched_kw:
        preview = ", ".join(matched_kw[:5])
        signals.append(
            {
                "category": "Bait Keywords",
                "severity": "medium" if len(matched_kw) == 1 else "high",
                "detail": f"Contains credential/urgency keywords: {preview}.",
            }
        )
    if features["count_hyphen"] >= 2 or features["count_at"] >= 1:
        signals.append(
            {
                "category": "Suspicious Symbols",
                "severity": "medium",
                "detail": (
                    f"Contains {int(features['count_hyphen'])} hyphen(s) and "
                    f"{int(features['count_at'])} '@' symbol(s)."
                ),
            }
        )
    if features["subdomain_count"] >= 2:
        signals.append(
            {
                "category": "Deep Subdomains",
                "severity": "medium",
                "detail": f"Uses {int(features['subdomain_count'])} subdomain levels before the registrable domain.",
            }
        )
    if features["is_suspicious_tld"] == 1.0:
        signals.append(
            {
                "category": "Unusual TLD",
                "severity": "medium",
                "detail": f"Top-level domain '.{comp.tld}' is frequently abused in phishing campaigns.",
            }
        )
    if features["url_length"] >= 75 or features["path_length"] >= 40:
        signals.append(
            {
                "category": "Long URL / Path",
                "severity": "low",
                "detail": (
                    f"Total length {int(features['url_length'])} chars "
                    f"(path + query: {int(features['path_length'])} chars)."
                ),
            }
        )

    return {
        "normalized_url": normalize_url(url),
        "scheme": comp.scheme,
        "hostname": comp.hostname,
        "tld": comp.tld,
        "subdomains": list(comp.subdomains),
        "path": comp.path,
        "query": comp.query,
        "matched_keywords": matched_kw,
        "features": features,
        "signals": signals,
    }
