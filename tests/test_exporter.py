"""
Unit tests for exporter.py — TXT and DOCX generation (fully offline).

Run with:  pytest tests/test_exporter.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exporter import (  # noqa: E402
    ExportError,
    _DOCX_AVAILABLE,
    build_docx,
    build_txt,
    safe_filename,
)

ARGS = dict(
    title="OpenAI ships new model",
    url="https://techcrunch.com/2025/10/26/openai-ships-new-model/",
    summary="OpenAI released a new model today. It is faster than before.",
    author="Jane Reporter",
    published="2025-10-26T09:00:00Z",
    original_words=1000,
    summary_words=20,
    num_chunks=2,
    model_name="facebook/bart-large-cnn",
)


# ---------------------------------------------------------------------------
# TXT
# ---------------------------------------------------------------------------

def test_txt_contains_required_fields():
    text = build_txt(**ARGS)
    assert "OpenAI ships new model" in text
    assert ARGS["url"] in text
    assert "Jane Reporter" in text
    assert ARGS["summary"] in text
    assert "Original words: 1000" in text
    assert "Summary words: 20" in text
    assert "facebook/bart-cnn" not in text          # sanity: exact model name
    assert "facebook/bart-large-cnn" in text


def test_txt_handles_missing_metadata():
    text = build_txt(
        title="Untitled story",
        url="https://techcrunch.com/2025/10/26/x/",
        summary="Some summary.",
    )
    assert "Author: Not available" in text
    assert "Published: Not available" in text


def test_txt_is_utf8_encodable():
    text = build_txt(**{**ARGS, "summary": "ملخص باللغة العربية — نص تجريبي."})
    assert "ملخص" in text
    assert text.encode("utf-8")


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

docx_missing = pytest.mark.skipif(
    not _DOCX_AVAILABLE,
    reason="python-docx is not installed in this environment.",
)


@docx_missing
def test_docx_returns_zip_bytes():
    data = build_docx(**ARGS)
    assert isinstance(data, (bytes, bytearray))
    assert data[:2] == b"PK"          # OOXML files are ZIP containers


@docx_missing
def test_docx_contains_title_and_summary():
    from docx import Document
    import io
    data = build_docx(**ARGS)
    document = Document(io.BytesIO(data))
    full_text = "\n".join(p.text for p in document.paragraphs)
    assert "OpenAI ships new model" in full_text
    assert ARGS["summary"] in full_text
    assert ARGS["url"] in full_text
    assert "Summary Statistics" in full_text


def test_docx_raises_exporterror_without_library(monkeypatch):
    """When python-docx is unavailable, build_docx must fail politely."""
    import exporter
    if exporter._DOCX_AVAILABLE:
        pytest.skip("python-docx installed; failure path not applicable.")
    with pytest.raises(ExportError):
        build_docx(**ARGS)


# ---------------------------------------------------------------------------
# Filenames
# ---------------------------------------------------------------------------

def test_safe_filename_basic():
    name = safe_filename("OpenAI ships: new model!", "txt")
    assert name.endswith(".txt")
    assert " " not in name
    assert ":" not in name


def test_safe_filename_empty_title():
    assert safe_filename("", "docx") == "summary-article.docx"
