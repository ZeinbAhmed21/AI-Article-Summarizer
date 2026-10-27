"""
text_processor.py — Text cleaning, counting, and token-aware chunking.

This module never touches the network and never loads the model. It only
transforms plain text, which makes it fast and easy to unit test.

العربية: هذه الوحدة "مطبخ النصوص": تنظيف المسافات، حذف بقايا HTML، عدّ
الكلمات، تقدير وقت القراءة، وتقسيم المقال إلى أجزاء قصيرة يفهمها النموذج.
"""

from __future__ import annotations

import re
from typing import Any, Callable, List

from config import MIN_ARTICLE_WORDS, READING_SPEED_WPM

# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

# Leftovers that sometimes survive HTML-to-text conversion.
_HTML_LEFTOVER_RE = re.compile(
    r"</?(?:p|div|span|br|section|article|header|footer|nav|ul|ol|li|"
    r"strong|em|b|i|a|h[1-6])\b[^>]*>",
    re.IGNORECASE,
)
_SCRIPT_STYLE_RE = re.compile(
    r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL
)
_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_TRAILING_SPACE_RE = re.compile(r"[ \t]+\n")
_BLANK_LINES_AT_EDGES_RE = re.compile(r"^\s*\n+|\n+\s*$")


def normalize_whitespace(text: str) -> str:
    """Collapse messy whitespace while keeping paragraph breaks.

    - tabs and runs of spaces become a single space
    - spaces around line breaks are removed
    - 3+ newlines become a blank line (paragraph break)
    - leading/trailing blank lines are removed
    """
    if not text:
        return ""
    text = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = _TRAILING_SPACE_RE.sub("\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    text = _BLANK_LINES_AT_EDGES_RE.sub("", text)
    return text.strip()


def strip_html_leftovers(text: str) -> str:
    """Remove script/style blocks and any raw HTML tags from plain text."""
    if not text:
        return ""
    text = _SCRIPT_STYLE_RE.sub(" ", text)
    text = _HTML_LEFTOVER_RE.sub("\n" if "<br" in text.lower() else " ", text)
    text = _TAG_RE.sub(" ", text)
    # Common encoded leftovers.
    text = text.replace("&nbsp;", " ").replace("&amp;", "&")
    text = text.replace("&quot;", '"').replace("&#39;", "'").replace("&lt;", "<")
    text = text.replace("&gt;", ">")
    return text


def clean_article_text(text: str) -> str:
    """Full pipeline: HTML leftovers -> whitespace normalization."""
    return normalize_whitespace(strip_html_leftovers(text or ""))


# ---------------------------------------------------------------------------
# Counting / stats
# ---------------------------------------------------------------------------

def paragraphs(text: str) -> List[str]:
    """Split cleaned text into non-empty paragraphs."""
    if not text:
        return []
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def count_words(text: str) -> int:
    """Count whitespace-separated words (0 for empty/None)."""
    if not text:
        return 0
    return len(text.split())


def estimate_reading_minutes(text: str, wpm: int = READING_SPEED_WPM) -> float:
    """Estimate reading time in minutes, rounded to one decimal."""
    if not text or wpm <= 0:
        return 0.0
    return round(count_words(text) / wpm, 1)


def format_reading_time(minutes: float) -> str:
    """Human label like '2 min read'. Always shows at least 1 minute."""
    if minutes <= 0:
        return "1 min read"
    whole = max(1, int(round(minutes)))
    return f"{whole} min read"


def has_min_words(text: str, minimum: int = MIN_ARTICLE_WORDS) -> bool:
    """Whether text is substantial enough to be treated as article content."""
    return count_words(text) >= minimum


def compression_ratio(original_words: int, summary_words: int) -> float:
    """Summary size relative to the original (0.0-1.0). Lower = more compressed.

    Example: 1000 original words + 100 summary words -> 0.10 (the summary is
    10% the size of the original).
    """
    if original_words <= 0 or summary_words <= 0:
        return 0.0
    return round(min(summary_words / original_words, 1.0), 3)


# ---------------------------------------------------------------------------
# Token-aware chunking
# ---------------------------------------------------------------------------

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> List[str]:
    """Very lightweight sentence splitter (punctuation + whitespace)."""
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


def _split_long_sentence(sentence: str, token_count: Callable[[str], int],
                         limit: int) -> List[str]:
    """Hard-split one oversized sentence into pieces under `limit` tokens."""
    words = sentence.split()
    pieces: List[str] = []
    current_words: List[str] = []
    current_len = 0
    for word in words:
        word_len = max(1, token_count(word))
        if current_words and current_len + word_len > limit:
            pieces.append(" ".join(current_words))
            current_words, current_len = [], 0
        current_words.append(word)
        current_len += word_len
    if current_words:
        pieces.append(" ".join(current_words))
    return pieces


def split_into_token_chunks(
    text: str,
    tokenizer: Any,
    max_tokens: int = 1024,
    reserve_tokens: int = 0,
) -> List[str]:
    """Split text into pieces that fit inside the model's token limit.

    `tokenizer` may be either a Hugging Face tokenizer object (anything with
    an .encode method) or a plain callable mapping text -> token ids.
    Boundaries follow sentence ends whenever possible; a single very long
    sentence is split on word boundaries instead.

    عربية: النموذج يقبل 1024 "توكن" كحد أقصى. هذه الدالة تقسم المقال الطويل
    إلى أجزاء تدخل كل منها في الحد، وتفضل أن تنتهي كل جزء عند نهاية جملة.
    """
    if not text:
        return []
    if hasattr(tokenizer, "encode"):
        encode = tokenizer.encode
    elif callable(tokenizer):
        encode = tokenizer
    else:
        raise TypeError(
            "tokenizer must be an object with .encode() or a callable"
        )
    limit = max_tokens - reserve_tokens
    if limit <= 0:
        raise ValueError("max_tokens must be larger than reserve_tokens")

    def token_count(chunk: str) -> int:
        return len(list(encode(chunk)))

    if token_count(text) <= limit:
        return [text]

    chunks: List[str] = []
    current = ""
    for sentence in split_sentences(text):
        candidate = f"{current} {sentence}".strip() if current else sentence
        if token_count(candidate) <= limit:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        if token_count(sentence) <= limit:
            current = sentence
        else:
            pieces = _split_long_sentence(sentence, token_count, limit)
            chunks.extend(pieces[:-1])
            current = pieces[-1] if pieces else ""
    if current:
        chunks.append(current)

    return [c for c in chunks if c.strip()]
