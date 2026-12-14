"""Dataset loading, UCI PhiUSIIL download support, and starter dataset generation.

Supports:
1. Loading the full UCI PhiUSIIL Phishing URL Dataset (235,795 URLs:
   134,850 legitimate [57%] and 100,945 phishing [43%]) from CSV.
2. Downloading the dataset archive from the UCI Machine Learning Repository.
3. Generating a stratified synthetic/curated starter dataset matching the
   57% legitimate / 43% phishing distribution so the project runs out of the box.

Internal target label convention (matching Confusion Matrix semantics):
    1 = PHISHING (positive class)
    0 = SAFE / Legitimate (negative class)
"""

from __future__ import annotations

import io
import random
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

UCI_PHIUSIIL_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PHIUSIIL_PATH = PROJECT_ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
DEFAULT_SAMPLE_PATH = PROJECT_ROOT / "data" / "sample_urls.csv"


@dataclass(frozen=True)
class DatasetInfo:
    """Metadata summarizing a loaded URL dataset."""

    source_name: str
    total_urls: int
    legitimate_count: int
    phishing_count: int
    legitimate_pct: float
    phishing_pct: float


def download_phiusiil_dataset(
    output_path: Path = DEFAULT_PHIUSIIL_PATH,
    timeout_seconds: int = 60,
) -> Path:
    """Download and extract the UCI PhiUSIIL Phishing URL Dataset CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(UCI_PHIUSIIL_ZIP_URL, timeout=timeout_seconds)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        csv_members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_members:
            raise RuntimeError("No CSV file found inside the UCI PhiUSIIL archive.")
        with archive.open(csv_members[0]) as src, open(output_path, "wb") as dst:
            dst.write(src.read())

    return output_path


def load_url_dataset(csv_path: Path | None = None) -> tuple[pd.DataFrame, DatasetInfo]:
    """Load URLs and normalized binary labels (`url`, `is_phishing`).

    If `csv_path` is None, prefers `data/PhiUSIIL_Phishing_URL_Dataset.csv` when
    present, otherwise ensures and loads `data/sample_urls.csv`.
    """
    if csv_path is None:
        if DEFAULT_PHIUSIIL_PATH.exists():
            csv_path = DEFAULT_PHIUSIIL_PATH
            source_name = "UCI PhiUSIIL Dataset"
        else:
            csv_path = ensure_sample_dataset(DEFAULT_SAMPLE_PATH)
            source_name = "Starter URL Dataset (PhiUSIIL-proportioned)"
    else:
        csv_path = Path(csv_path)
        source_name = csv_path.name

    df = pd.read_csv(csv_path)
    normalized = _normalize_dataframe_columns(df)

    total = len(normalized)
    phishing_count = int(normalized["is_phishing"].sum())
    legitimate_count = total - phishing_count
    info = DatasetInfo(
        source_name=source_name,
        total_urls=total,
        legitimate_count=legitimate_count,
        phishing_count=phishing_count,
        legitimate_pct=round((legitimate_count / total) * 100, 2) if total else 0.0,
        phishing_pct=round((phishing_count / total) * 100, 2) if total else 0.0,
    )
    return normalized, info


def _normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize supported CSV schemas into (`url`, `is_phishing`) where 1=phishing."""
    col_map = {col.lower(): col for col in df.columns}

    if "url" not in col_map:
        raise ValueError("Dataset CSV must contain a 'url' or 'URL' column.")
    url_col = col_map["url"]

    if "is_phishing" in col_map:
        labels = df[col_map["is_phishing"]].astype(int)
    elif "label" in col_map:
        # In UCI PhiUSIIL, label == 1 denotes legitimate and label == 0 denotes phishing.
        raw_labels = df[col_map["label"]].astype(int)
        if "filename" in col_map or "urlsimilarityindex" in col_map or "charcontinuationrate" in col_map:
            labels = (raw_labels == 0).astype(int)
        else:
            labels = raw_labels
    else:
        raise ValueError("Dataset CSV must contain either 'is_phishing' or 'label'.")

    result = pd.DataFrame(
        {
            "url": df[url_col].astype(str).str.strip(),
            "is_phishing": labels,
        }
    )
    result = result[result["url"].str.len() > 0].drop_duplicates(subset=["url"]).reset_index(drop=True)
    return result


def ensure_sample_dataset(output_path: Path = DEFAULT_SAMPLE_PATH, total_rows: int = 2400) -> Path:
    """Create the starter CSV if missing and return its path."""
    if not output_path.exists():
        generate_sample_dataset(output_path=output_path, total_rows=total_rows)
    return output_path


def generate_sample_dataset(
    output_path: Path = DEFAULT_SAMPLE_PATH,
    total_rows: int = 2400,
    seed: int = 42,
) -> Path:
    """Generate a realistic stratified sample URL dataset (57% safe, 43% phishing)."""
    rng = random.Random(seed)
    n_safe = round(total_rows * 0.5719)
    n_phishing = total_rows - n_safe

    safe_domains = [
        "google.com",
        "github.com",
        "microsoft.com",
        "apple.com",
        "wikipedia.org",
        "python.org",
        "mozilla.org",
        "amazon.com",
        "nytimes.com",
        "stackoverflow.com",
        "linkedin.com",
        "cloudflare.com",
        "mit.edu",
        "stanford.edu",
        "uci.edu",
        "stripe.com",
        "paypal.com",
        "bbc.co.uk",
        "coursera.org",
        "kaggle.com",
        "my-university-portal.edu",
        "cloud-status-page.io",
        "open-source-docs.org",
        "local-news-daily.info",
    ]
    safe_paths = [
        "",
        "/docs",
        "/about",
        "/pricing",
        "/blog/security-update",
        "/products/cloud",
        "/search?q=machine+learning&page=2",
        "/en-us/support/ticket?id=4412",
        "/courses/data-science",
        "/repositories/ml-pipeline",
        "/login",
        "/signin?redirect=dashboard",
        "/account/settings/security",
        "/billing/invoice?month=11",
    ]
    safe_subdomains = ["", "www.", "docs.", "support.", "blog.", "learn.", "developer.", "auth.sso."]

    phish_brands = [
        ("paypal", "paypa1"),
        ("apple", "app1e"),
        ("microsoft", "micr0soft"),
        ("amazon", "amaz0n"),
        ("google", "g00gle"),
        ("netflix", "netf1ix"),
        ("chase", "ch4se"),
        ("wellsfargo", "we11sfargo"),
        ("dropbox", "dr0pbox"),
        ("github", "g1thub"),
    ]
    bait_words = [
        "secure",
        "login",
        "verify",
        "update",
        "account",
        "confirm",
        "banking",
        "signin",
        "unlock",
        "billing",
        "credential",
        "urgent",
    ]
    risky_tlds = ["com", "tk", "xyz", "top", "ml", "info", "click", "online", "site", "cf"]
    phish_paths = [
        "/update/account?id={num}",
        "/signin/verify?session={token}",
        "/webscr?cmd=login&token={token}",
        "/secure/billing/confirm?user={num}&ref={token}",
        "/auth/password-reset?ticket={num}",
        "/portal/suspend-notice/{token}",
        "/home/{token}",
        "/",
    ]

    records: list[tuple[str, int]] = []
    seen: set[str] = set()

    # Generate legitimate URLs (label = 0)
    idx = 0
    while len(records) < n_safe:
        domain = safe_domains[idx % len(safe_domains)]
        sub = rng.choice(safe_subdomains)
        path = rng.choice(safe_paths)
        scheme = "https" if rng.random() > 0.14 else "http"
        if rng.random() < 0.30 and "?" not in path:
            path = f"{path}/item-{rng.randint(10, 9999)}"
        url = f"{scheme}://{sub}{domain}{path}"
        if url not in seen:
            seen.add(url)
            records.append((url, 0))
        idx += 1

    # Generate phishing URLs (label = 1)
    while len(records) < total_rows:
        real_brand, spoof_brand = rng.choice(phish_brands)
        w1, w2 = rng.sample(bait_words, 2)
        tld = rng.choice(risky_tlds)
        num = rng.randint(10000, 999999)
        token = f"{rng.randint(1000, 9999)}ab{rng.randint(10, 99)}"
        path = rng.choice(phish_paths).format(num=num, token=token)
        scheme = "http" if rng.random() < 0.62 else "https"

        pattern = rng.random()
        if pattern < 0.14:
            # IP address host phishing URL
            ip = f"{rng.randint(45, 210)}.{rng.randint(10, 250)}.{rng.randint(1, 250)}.{rng.randint(2, 250)}"
            url = f"{scheme}://{ip}/{real_brand}-{w1}{path}"
        elif pattern < 0.42:
            # Look-alike brand + bait keywords + subdomain
            url = f"{scheme}://{w1}-{w2}.{spoof_brand}-{rng.choice(bait_words)}.{tld}{path}"
        elif pattern < 0.68:
            # Deep subdomain chain impersonating brand
            url = f"{scheme}://{real_brand}.{w1}.{w2}-portal.service-{num}.{tld}{path}"
        elif pattern < 0.86:
            # '@' redirect / hyphenated bait domain
            prefix = f"{real_brand}@" if rng.random() < 0.35 else ""
            url = f"{scheme}://{prefix}{real_brand}-{w1}-{w2}.{tld}{path}"
        else:
            # Stealthier phishing URL (HTTPS + shorter path + risky TLD or subtle spoof)
            url = f"https://{spoof_brand}.{tld}/portal/{num}"

        if url not in seen:
            seen.add(url)
            records.append((url, 1))

    rng.shuffle(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records, columns=["url", "is_phishing"])
    df.to_csv(output_path, index=False)
    return output_path
