"""
download_model.py — Pre-download the summarization model from the terminal.

Why this exists: the first "Generate Summary" click downloads the model
(~1.6 GB). If the connection drops mid-download, the app fails with a model
loading error. Running this script resumes/repairs the download safely, and
the Streamlit app picks the model up automatically afterwards (no restart).

Usage (with your virtual environment activated):

    python download_model.py

Options:

    python download_model.py --check     # only check if the model is ready
    python download_model.py --endpoint https://hf-mirror.com
                                          # use a mirror if huggingface.co
                                          # CDN is blocked on your network

عربي: هذا السكريبت يحمّل النموذج (~1.6 جيجا) مرة واحدة من الطرفية،
ويساعدك تعرف هل التحميل مكتمل أو ناقص. بعد نجاحه، افتح التطبيق واضغط
Generate Summary عادي — هيشتغل فوراً بدون تحميل جديد.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

MODEL_NAME = "facebook/bart-large-cnn"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download or verify the BART summarization model."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only report whether the model is already downloaded.",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help="Optional mirror endpoint, e.g. https://hf-mirror.com",
    )
    args = parser.parse_args()

    if args.endpoint:
        # Must be set before huggingface_hub is imported.
        os.environ["HF_ENDPOINT"] = args.endpoint
        print(f"Using endpoint: {args.endpoint}")

    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        print(
            "ERROR: torch/transformers are not installed.\n"
            "Run:  pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    if args.check:
        try:
            from transformers import AutoConfig
            AutoConfig.from_pretrained(MODEL_NAME, local_files_only=True)
            print(f"OK: {MODEL_NAME} is fully downloaded and cached.")
            return 0
        except Exception:
            print(
                f"NOT READY: {MODEL_NAME} is missing or incomplete.\n"
                "Run:  python download_model.py"
            )
            return 2

    started = time.time()
    print(f"Downloading {MODEL_NAME} (~1.6 GB, resumable if interrupted)...")
    print("Keep this window open. The Streamlit app can stay closed.\n")
    try:
        AutoTokenizer.from_pretrained(MODEL_NAME)
        print(f"  tokenizer done ({time.time() - started:.0f}s)")
        AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        print(f"  model weights done ({time.time() - started:.0f}s)")
    except Exception as exc:
        print(f"\nDOWNLOAD FAILED: {exc}", file=sys.stderr)
        print(
            "Tips:\n"
            "  - Re-run this script: it resumes where it stopped.\n"
            "  - If huggingface.co is blocked, try:\n"
            "      python download_model.py --endpoint https://hf-mirror.com\n"
            "  - Check free disk space (need ~3 GB free) and internet.",
            file=sys.stderr,
        )
        return 1

    print(f"\nSUCCESS: {MODEL_NAME} is ready. Start the app with:")
    print("  python -m streamlit run app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
