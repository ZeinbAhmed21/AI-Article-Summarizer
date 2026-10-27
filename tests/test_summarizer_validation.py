"""
Unit tests for summarizer.py validation logic — OFFLINE, no model needed.

These cover the guards that run BEFORE the (heavy) model load:
empty input, too-short input, unknown presets, and result statistics.
Loading facebook/bart-large-cnn itself is not tested automatically —
it requires a ~1.6 GB download (see download_model.py).

Run with:  pytest tests/test_summarizer_validation.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from summarizer import (  # noqa: E402
    InputTooShortError,
    Summarizer,
    SummaryResult,
    get_summarizer,
)


def test_empty_input_raises_before_model_load():
    """Empty text must fail fast with a clear message (no torch needed)."""
    s = Summarizer()
    assert s.is_loaded is False
    with pytest.raises(InputTooShortError):
        s.summarize("")


def test_none_input_raises():
    with pytest.raises(InputTooShortError):
        Summarizer().summarize(None)


def test_too_short_input_raises():
    """Under the minimum word count the summarizer refuses politely."""
    with pytest.raises(InputTooShortError):
        Summarizer().summarize("Too short to matter.")


def test_unknown_preset_raises_value_error():
    with pytest.raises(ValueError):
        # Valid length text, but an unknown preset name.
        Summarizer().summarize(
            " ".join(["word"] * 40) + ".",
            preset="Extra Huge",
        )


def test_summarizer_starts_unloaded():
    s = Summarizer()
    assert s.is_loaded is False
    assert s.model_name == "facebook/bart-large-cnn"


def test_singleton_is_shared():
    """The app must never create two copies of the model object."""
    assert get_summarizer() is get_summarizer()


# ---------------------------------------------------------------------------
# SummaryResult statistics (pure data, no model involved)
# ---------------------------------------------------------------------------

def _result(**overrides):
    base = dict(
        summary="A concise summary sentence.",
        original_words=1000,
        summary_words=20,
        num_chunks=3,
        passes=2,
        model_name="facebook/bart-large-cnn",
        device="cpu",
        elapsed_seconds=12.3,
        preset="Medium",
    )
    base.update(overrides)
    return SummaryResult(**base)


def test_result_ratio_and_label():
    r = _result()
    assert r.ratio == 0.02
    assert r.ratio_label == "2%"


def test_result_ratio_zero_safe():
    r = _result(original_words=0, summary_words=0)
    assert r.ratio == 0.0


def test_result_fields():
    r = _result()
    assert r.summary_words == 20
    assert r.num_chunks == 3
    assert r.passes == 2
    assert r.device == "cpu"
