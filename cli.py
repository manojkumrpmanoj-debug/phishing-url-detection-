"""Command-line interface for Phishing URL Detection Using Machine Learning.

Usage:
    python cli.py train
    python cli.py check "http://secure-login.paypa1-verify.com/update/account?id=48213"
    python cli.py download-data
    python cli.py serve --port 5000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly without editable install
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from phishing_detector.dataset import download_phiusiil_dataset  # noqa: E402
from phishing_detector.pipeline import run_training_pipeline  # noqa: E402
from phishing_detector.predict import PhishingPredictor  # noqa: E402
from phishing_detector.whois_lookup import lookup_domain_age_days  # noqa: E402


def cmd_train(args: argparse.Namespace) -> int:
    """Train and evaluate all four classifiers and persist the best model."""
    dataset_path = Path(args.dataset) if args.dataset else None
    metrics = run_training_pipeline(dataset_path=dataset_path, max_rows=args.max_rows)
    print(f"Dataset: {metrics['dataset']['source_name']} ({metrics['dataset']['total_urls']} URLs)")
    print(
        f"Split:   {metrics['split']['train_size']} train / "
        f"{metrics['split']['test_size']} test (stratified 80/20)"
    )
    print("\nClassifier Comparison:")
    header = f"{'Model':<22} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'ROC-AUC':>8}"
    print(header)
    print("-" * len(header))
    for item in metrics["models"]:
        marker = " *" if item["is_best"] else ""
        print(
            f"{item['name'] + marker:<22} "
            f"{item['accuracy']:>8.4f} "
            f"{item['precision']:>8.4f} "
            f"{item['recall']:>8.4f} "
            f"{item['f1_score']:>8.4f} "
            f"{item['roc_auc']:>8.4f}"
        )
    print(f"\nBest model deployed: {metrics['best_model']}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Classify one URL from the command line."""
    predictor = PhishingPredictor()
    result = predictor.predict(args.url)
    whois_age = lookup_domain_age_days(args.url) if args.whois else None

    if args.json:
        payload = result.to_dict()
        if args.whois:
            payload["whois_domain_age_days"] = whois_age
        print(json.dumps(payload, indent=2))
        return 0

    print(f"URL:        {result.url}")
    print(f"Verdict:    {result.label}")
    print(f"Phishing %: {result.phishing_probability * 100:.2f}%")
    print(f"Safe %:     {result.safe_probability * 100:.2f}%")
    print(f"Model:      {result.model_name}")
    print(f"Latency:    {result.latency_ms:.3f} ms")
    if args.whois:
        age_text = f"{whois_age} days" if whois_age is not None else "Unavailable / hidden"
        print(f"Domain age: {age_text}")
    if result.signals:
        print("\nRisk Signals:")
        for sig in result.signals:
            print(f"  - [{sig['severity'].upper()}] {sig['category']}: {sig['detail']}")
    else:
        print("\nRisk Signals: None detected.")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    """Download the full UCI PhiUSIIL Phishing URL Dataset."""
    output_path = Path(args.output) if args.output else None
    print("Downloading UCI PhiUSIIL Phishing URL Dataset...")
    path = download_phiusiil_dataset(output_path=output_path) if output_path else download_phiusiil_dataset()
    print(f"Saved dataset to {path}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Start the Flask web dashboard."""
    from app import create_app

    app = create_app()
    app.run(host=args.host, port=args.port, debug=args.debug)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(description="Phishing URL Detection ML CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train", help="Train and compare all 4 classifiers")
    train_p.add_argument("--dataset", type=str, default=None, help="Optional CSV path")
    train_p.add_argument("--max-rows", type=int, default=None, help="Optional stratified row cap")
    train_p.set_defaults(func=cmd_train)

    check_p = subparsers.add_parser("check", help="Classify a URL as SAFE or PHISHING")
    check_p.add_argument("url", type=str, help="URL to inspect")
    check_p.add_argument("--whois", action="store_true", help="Also attempt optional WHOIS age lookup")
    check_p.add_argument("--json", action="store_true", help="Output result as JSON")
    check_p.set_defaults(func=cmd_check)

    dl_p = subparsers.add_parser("download-data", help="Download UCI PhiUSIIL dataset")
    dl_p.add_argument("--output", type=str, default=None, help="Output CSV path")
    dl_p.set_defaults(func=cmd_download)

    serve_p = subparsers.add_parser("serve", help="Run the web dashboard")
    serve_p.add_argument("--host", type=str, default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=5000)
    serve_p.add_argument("--debug", action="store_true")
    serve_p.set_defaults(func=cmd_serve)

    return parser


def main() -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
