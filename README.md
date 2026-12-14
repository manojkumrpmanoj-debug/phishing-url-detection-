# Phishing URL Detection Using Machine Learning

Classifying links as **SAFE** or **PHISHING** from their URL structure in milliseconds, with calibrated probability scores and transparent structural risk signals.

**Author:** MANOJ KUMAR P  
**Reg. No:** `2023BCSE07AED387`

---

## Why Phishing URLs Are a Problem
- **The threat:** Phishing links imitate trusted brands (e.g., `http://secure-login.paypa1-verify.com/update/account?id=48213`) to steal passwords, card details, and personal data.
- **Why lists fall short:** New phishing domains appear continuously, leaving static blocklists behind.
- **The objective:** Extract structural numeric features directly from any URL and classify it as **SAFE** or **PHISHING** with a probability score users can trust.

---

## Extracted URL Features
`src/phishing_detector/features.py` extracts 24 structural features in milliseconds without blocking on external network calls:
1. **Length:** Total URL length, domain length, path + query length, query length.
2. **Symbols & Digits:** Counts of `@`, `-`, `?`, `=`, `.`, `/`, `_`, `%`, total digits, digit ratio, domain digit count, and look-alike digit substitution (`paypa1` / homoglyphs).
3. **Host Details:** HTTPS presence (`is_https`), raw IP host detection (`has_ip_address`), explicit port (`has_port`).
4. **TLD & Subdomains:** Subdomain depth, TLD length, unusual/high-risk TLDs.
5. **Bait Keywords:** Presence and count of credential/urgency keywords (`login`, `verify`, `secure`, `update`, `account`, `banking`, etc.).
6. **Optional WHOIS Domain Age:** `src/phishing_detector/whois_lookup.py` provides an optional port-43 WHOIS lookup helper that degrades gracefully when WHOIS is slow or privacy-redacted.

---

## Dataset & Machine Learning Pipeline
- **Dataset support (`src/phishing_detector/dataset.py`):**
  - Supports the full **UCI PhiUSIIL Phishing URL Dataset** (235,795 URLs: 134,850 legitimate [57%], 100,945 phishing [43%]) via `python cli.py download-data` or by placing `PhiUSIIL_Phishing_URL_Dataset.csv` in `data/`.
  - Ships with a stratified starter dataset generator (`data/sample_urls.csv`, 2,400 URLs matching the 57% / 43% class distribution) so the project trains and runs out of the box.
- **5-Step Pipeline (`src/phishing_detector/pipeline.py`):**
  1. **Collect** labelled safe and phishing URLs.
  2. **Extract** 24 numeric structural features per URL.
  3. **Split** 80% training / 20% testing (stratified).
  4. **Train** and compare 4 classifiers:
     - **Logistic Regression** (with `StandardScaler`)
     - **Decision Tree**
     - **Random Forest**
     - **Gradient Boosting**
  5. **Evaluate** on Accuracy, Precision, Recall, F1 Score, ROC-AUC, and Confusion Matrix (`TP`, `FN`, `FP`, `TN`), then deploy the top model to `models/best_model.joblib`.

---

## Project Structure
```text
phishing-url-detection/
├── app.py                        # Flask web dashboard & JSON API
├── cli.py                        # CLI for training, checking URLs, downloading data, serving UI
├── requirements.txt
├── src/phishing_detector/
│   ├── __init__.py
│   ├── features.py               # URL structural feature extractor & anatomy analyzer
│   ├── whois_lookup.py           # Optional WHOIS domain age lookup
│   ├── dataset.py                # UCI PhiUSIIL loader/downloader + starter dataset generator
│   ├── pipeline.py               # 5-step ML pipeline & 4-classifier benchmark
│   └── predict.py                # Millisecond inference wrapper
├── templates/index.html          # Web dashboard UI
├── static/
│   ├── style.css
│   └── app.js
└── tests/
    ├── test_features.py
    ├── test_pipeline.py
    └── test_app.py
```

---

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train & compare all 4 classifiers (uses starter dataset, or UCI PhiUSIIL if downloaded)
python cli.py train

# 4. Inspect a URL from the CLI
python cli.py check "http://secure-login.paypa1-verify.com/update/account?id=48213"

# 5. Launch the web dashboard
python cli.py serve --port 5000
```

### Optional: Train on the Full UCI PhiUSIIL Dataset (235,795 URLs)
```powershell
python cli.py download-data
python cli.py train
```

### Run Automated Tests
```powershell
pytest -v
```
