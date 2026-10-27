"""
Tests for the speed/efficiency features — OFFLINE, no model needed:
  * chunk_output_budget(): per-chunk output token budgeting
  * get_latest_articles(): concurrent fetching with mocked network

Run with:  pytest tests/test_speed_features.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scraper  # noqa: E402
from scraper import Article, ExtractionError, get_latest_articles  # noqa: E402
from summarizer import chunk_output_budget  # noqa: E402


# ---------------------------------------------------------------------------
# chunk_output_budget
# ---------------------------------------------------------------------------

def test_budget_single_chunk_is_full_preset():
    assert chunk_output_budget(1, 140) == 140


def test_budget_zero_chunks_is_full_preset():
    # Defensive: degenerate input behaves like a single chunk.
    assert chunk_output_budget(0, 230) == 230


def test_budget_two_chunks_slice_of_target():
    # Medium (140) / 2 chunks with factor 1.6 -> 112, never above preset.
    value = chunk_output_budget(2, 140)
    assert 60 <= value <= 140


def test_budget_many_chunks_hits_floor_not_zero():
    # A huge article (20 chunks) must still give each chunk a usable budget.
    assert chunk_output_budget(20, 140) == 60


def test_budget_never_exceeds_preset():
    for n in range(1, 12):
        assert chunk_output_budget(n, 100) <= 100


# ---------------------------------------------------------------------------
# get_latest_articles with mocked network (exercises the parallel path)
# ---------------------------------------------------------------------------

def _make_article(url: str, i: int) -> Article:
    return Article(
        url=url,
        title=f"Title {i}",
        content=" ".join(["word"] * 60),
        author="Tester",
        published="2026-01-01T00:00:00+00:00",
    )


def test_get_latest_articles_parallel_preserves_order(monkeypatch):
    """pool.map must keep homepage link order even with concurrency."""
    home = "<html>" + "".join(
        f'<a href="https://techcrunch.com/2026/01/0{i}/slug-{i}/">a</a>'
        for i in range(4)
    ) + "</html>"

    monkeypatch.setattr(scraper, "fetch_page", lambda url, timeout=15: home)
    monkeypatch.setattr(
        scraper,
        "fetch_article",
        lambda url, timeout=15: _make_article(
            url, int(url.strip("/").split("-")[-1])
        ),
    )
    monkeypatch.setattr(scraper, "ARTICLE_FETCH_WORKERS", 3)

    articles = get_latest_articles(limit=3)
    assert len(articles) == 3
    assert [a.url for a in articles] == [
        "https://techcrunch.com/2026/01/00/slug-0/",
        "https://techcrunch.com/2026/01/01/slug-1/",
        "https://techcrunch.com/2026/01/02/slug-2/",
    ]


def test_get_latest_articles_skips_broken_candidates(monkeypatch):
    """One failing candidate must not kill the whole library load."""
    home = "<html>" + "".join(
        f'<a href="https://techcrunch.com/2026/01/0{i}/slug-{i}/">a</a>'
        for i in range(4)
    ) + "</html>"

    monkeypatch.setattr(scraper, "fetch_page", lambda url, timeout=15: home)

    def fake_fetch(url, timeout=15):
        if "slug-1" in url:
            raise scraper.PageNotFoundError("404", url)
        return _make_article(url, int(url.strip("/").split("-")[-1]))

    monkeypatch.setattr(scraper, "fetch_article", fake_fetch)
    monkeypatch.setattr(scraper, "ARTICLE_FETCH_WORKERS", 3)

    articles = get_latest_articles(limit=3)
    assert len(articles) == 3
    assert all("slug-1" not in a.url for a in articles)


def test_get_latest_articles_raises_when_all_fail(monkeypatch):
    home = ('<html><a href="https://techcrunch.com/2026/01/01/x/">a</a>'
            "</html>")
    monkeypatch.setattr(scraper, "fetch_page", lambda url, timeout=15: home)

    def fake_fetch(url, timeout=15):
        raise scraper.PageNotFoundError("404", url)

    monkeypatch.setattr(scraper, "fetch_article", fake_fetch)

    with pytest.raises(ExtractionError):
        get_latest_articles(limit=3)


def test_fetching_stays_polite(monkeypatch):
    """Even with many candidates, concurrency never exceeds the worker cap."""
    import threading
    import time

    home = "<html>" + "".join(
        f'<a href="https://techcrunch.com/2026/01/0{i}/slug-{i}/">a</a>'
        for i in range(6)
    ) + "</html>"
    monkeypatch.setattr(scraper, "fetch_page", lambda url, timeout=15: home)
    monkeypatch.setattr(scraper, "ARTICLE_FETCH_WORKERS", 3)

    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    def fake_fetch(url, timeout=15):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.05)          # force overlap between workers
        with lock:
            state["active"] -= 1
        return _make_article(url, int(url.strip("/").split("-")[-1]))

    monkeypatch.setattr(scraper, "fetch_article", fake_fetch)

    articles = get_latest_articles(limit=6)
    assert len(articles) == 6
    assert state["peak"] <= 3, f"politeness cap exceeded: {state['peak']}"
