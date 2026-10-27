"""
Unit tests for text_processor.py — deterministic, offline, fast.

Run with:  pytest tests/test_text_processor.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from text_processor import (  # noqa: E402
    clean_article_text,
    compression_ratio,
    count_words,
    estimate_reading_minutes,
    format_reading_time,
    has_min_words,
    normalize_whitespace,
    paragraphs,
    split_into_token_chunks,
    split_sentences,
    strip_html_leftovers,
)


class FakeWordTokenizer:
    """Tokenizer stand-in: one token per whitespace-separated word.

    Lets us test chunk boundaries without downloading the BART model.
    """

    def encode(self, text):
        return list(range(len(text.split())))


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def test_empty_text_cleaning():
    assert clean_article_text("") == ""
    assert clean_article_text(None) == ""
    assert normalize_whitespace("") == ""
    assert strip_html_leftovers("") == ""
    assert count_words("") == 0
    assert count_words(None) == 0
    assert paragraphs("") == []


def test_whitespace_normalization():
    messy = "  Hello   world.  \n\n\n\n Next   paragraph.  "
    assert normalize_whitespace(messy) == "Hello world.\n\nNext paragraph."


def test_html_leftovers_removed():
    dirty = "<p>Hello <b>world</b></p><script>alert(1)</script><p>Bye</p>"
    cleaned = clean_article_text(dirty)
    assert "<p>" not in cleaned
    assert "alert" not in cleaned
    assert "Hello world" in cleaned
    assert "Bye" in cleaned


def test_entities_decoded():
    assert "a b" in strip_html_leftovers("a&nbsp;b")
    assert "Tom & Jerry" in strip_html_leftovers("Tom &amp; Jerry")


def test_paragraph_boundaries_preserved():
    text = "First paragraph here.\n\nSecond paragraph here."
    assert paragraphs(text) == ["First paragraph here.",
                                "Second paragraph here."]


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------

def test_word_counting():
    assert count_words("one two three") == 3
    assert count_words("  spaced   out   words  ") == 3
    assert count_words("   ") == 0


def test_reading_time_estimation():
    text = " ".join(["word"] * 440)          # 440 words @ 220 wpm = 2 min
    assert estimate_reading_minutes(text) == 2.0
    assert format_reading_time(0) == "1 min read"
    assert format_reading_time(2.0) == "2 min read"
    assert format_reading_time(0.4) == "1 min read"


def test_has_min_words():
    assert has_min_words(" ".join(["w"] * 40), 40) is True
    assert has_min_words(" ".join(["w"] * 39), 40) is False


def test_compression_ratio():
    assert compression_ratio(1000, 100) == 0.1
    assert compression_ratio(0, 100) == 0.0
    assert compression_ratio(100, 500) == 1.0   # capped at 1.0


# ---------------------------------------------------------------------------
# Sentence splitting & chunking
# ---------------------------------------------------------------------------

def test_split_sentences():
    assert split_sentences("One. Two! Three? Four.") == \
        ["One.", "Two!", "Three?", "Four."]
    assert split_sentences("") == []


def test_chunking_short_text_returns_single_chunk():
    tokenizer = FakeWordTokenizer()
    text = "Only a few words here."
    chunks = split_into_token_chunks(text, tokenizer, max_tokens=10)
    assert chunks == [text]


def test_chunking_empty_text():
    assert split_into_token_chunks("", FakeWordTokenizer(), 10) == []


def test_chunking_respects_token_limit():
    tokenizer = FakeWordTokenizer()
    # 10 sentences x 5 words = 50 words -> limit 8 words per chunk
    sentences = " ".join(f"Sentence {i} has five words." for i in range(10))
    chunks = split_into_token_chunks(sentences, tokenizer, max_tokens=8)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.split()) <= 8
    # No words are lost: every word of the input appears somewhere.
    original_words = sorted(sentences.split())
    chunk_words = sorted(w for c in chunks for w in c.split())
    assert original_words == chunk_words


def test_chunking_splits_oversized_single_sentence():
    tokenizer = FakeWordTokenizer()
    long_sentence = " ".join(["word"] * 25) + "."   # one sentence, 25 tokens
    chunks = split_into_token_chunks(long_sentence, tokenizer, max_tokens=10)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk.split()) <= 10
    assert sum(len(c.split()) for c in chunks) == 25


def test_chunking_invalid_limit_raises():
    import pytest
    with pytest.raises(ValueError):
        split_into_token_chunks("some text", FakeWordTokenizer(),
                                max_tokens=5, reserve_tokens=5)
