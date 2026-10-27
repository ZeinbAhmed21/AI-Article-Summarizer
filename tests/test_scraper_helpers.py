"""
Unit tests for scraper.py helpers — offline; network calls are mocked.

Run with:  pytest tests/test_scraper_helpers.py
Live check (network required, opt-in):  set RUN_LIVE_TESTS=1
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scraper import (  # noqa: E402
    AccessDeniedError,
    ExtractionError,
    NetworkError,
    PageNotFoundError,
    RateLimitError,
    RequestTimeoutError,
    UnsupportedURLError,
    build_article,
    discover_article_links,
    ensure_supported_article_url,
    extract_author,
    extract_date,
    extract_paragraphs,
    extract_title,
    fetch_article,
    fetch_page,
    is_supported_article_url,
    normalize_url,
)

VALID_URL = "https://techcrunch.com/2025/10/26/openai-ships-new-model/"

SAMPLE_HTML = """
<html><head>
  <meta property="og:title" content="OpenAI ships new model" />
  <meta property="og:image" content="https://example.com/img.jpg" />
  <meta name="author" content="Jane Reporter" />
  <meta property="article:published_time" content="2025-10-26T09:00:00Z" />
</head>
<body>
  <nav><a href="https://techcrunch.com/category/ai/">AI</a></nav>
  <div class="article-content">
    <p>This is the first substantial paragraph of the article with enough
    words to be kept by the extractor without any doubt at all.</p>
    <p>Short</p>
    <p>This is the second substantial paragraph and it also has plenty of
    words so the minimum length filter will accept it as real content.</p>
  </div>
</body></html>
"""


# ---------------------------------------------------------------------------
# URL validation
# ---------------------------------------------------------------------------

def test_valid_article_url_accepted():
    assert is_supported_article_url(VALID_URL) is True


def test_url_without_scheme_accepted_after_normalization():
    assert normalize_url("techcrunch.com/2025/10/26/openai-ships-new-model/") == \
        "https://techcrunch.com/2025/10/26/openai-ships-new-model/"
    assert is_supported_article_url(
        "techcrunch.com/2025/10/26/openai-ships-new-model/"
    ) is True


def test_homepage_is_not_an_article_url():
    assert is_supported_article_url("https://techcrunch.com/") is False


def test_unsupported_domain_rejected():
    assert is_supported_article_url(
        "https://medium.com/@someone/ai-is-fun-abc123"
    ) is False
    assert is_supported_article_url(
        "https://techcrunch.com.evil.example/2025/10/26/slug/"
    ) is False


def test_ensure_supported_raises_for_bad_url():
    with pytest.raises(UnsupportedURLError):
        ensure_supported_article_url("https://example.com/not-techcrunch")
    assert ensure_supported_article_url(VALID_URL) == VALID_URL


# ---------------------------------------------------------------------------
# Link discovery
# ---------------------------------------------------------------------------

def test_discover_links_filters_and_deduplicates():
    html = """
    <a href="https://techcrunch.com/2025/10/26/first-article/">First</a>
    <a href="https://techcrunch.com/2025/10/26/first-article/">Duplicate</a>
    <a href="https://techcrunch.com/category/ai/">Category</a>
    <a href="https://techcrunch.com/2025/10/25/second-article/">Second</a>
    <a href="https://example.com/2025/10/26/other/">Other site</a>
    """
    links = discover_article_links(html)
    assert links == [
        "https://techcrunch.com/2025/10/26/first-article/",
        "https://techcrunch.com/2025/10/25/second-article/",
    ]


def test_discover_links_respects_limit():
    html = " ".join(
        f'<a href="https://techcrunch.com/2025/10/2{i}/slug-{i}/">x</a>'
        for i in range(5)
    )
    assert len(discover_article_links(html, limit=3)) == 3


# ---------------------------------------------------------------------------
# Metadata & body extraction
# ---------------------------------------------------------------------------

def test_extract_metadata_with_fallbacks():
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(SAMPLE_HTML, "lxml")
    assert extract_title(soup) == "OpenAI ships new model"
    assert extract_author(soup) == "Jane Reporter"
    assert extract_date(soup) == "2025-10-26T09:00:00Z"


def test_missing_metadata_returns_none_not_invented():
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(
        "<html><head><title>Bare page</title></head><body></body></html>",
        "lxml",
    )
    assert extract_author(soup) is None
    assert extract_date(soup) is None


def test_extract_paragraphs_skips_short_junk():
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(SAMPLE_HTML, "lxml")
    paras = extract_paragraphs(soup)
    assert len(paras) == 2          # "Short" paragraph filtered out
    assert all("substantial paragraph" in p for p in paras)


def test_build_article_success():
    article = build_article(SAMPLE_HTML, VALID_URL)
    assert article.title == "OpenAI ships new model"
    assert article.author == "Jane Reporter"
    assert article.word_count > 30
    assert len(article.paragraphs) == 2


def test_build_article_without_body_raises():
    html = "<html><head><title>Empty story</title></head><body></body></html>"
    with pytest.raises(ExtractionError):
        build_article(html, VALID_URL)


def test_build_article_too_short_raises():
    html = ("<html><head><title>Tiny</title></head><body>"
            "<div class='article-content'><p>Way too short.</p></div>"
            "</body></html>")
    with pytest.raises(ExtractionError):
        build_article(html, VALID_URL)


def test_fetch_article_rejects_unsupported_url_before_any_request():
    with pytest.raises(UnsupportedURLError):
        fetch_article("https://example.com/2025/10/26/slug/")


# ---------------------------------------------------------------------------
# HTTP status handling (network mocked)
# ---------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, status_code=200, text="<html>ok</html>"):
        self.status_code = status_code
        self.text = text


def _fake_get_factory(response=None, raise_exc=None):
    def fake_get(*args, **kwargs):
        if raise_exc is not None:
            raise raise_exc
        return response
    return fake_get


def test_fetch_page_success(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", _fake_get_factory(_FakeResponse()))
    assert "ok" in fetch_page("https://techcrunch.com/2025/10/26/slug/")


def test_fetch_page_maps_403(monkeypatch):
    import requests
    monkeypatch.setattr(
        requests, "get",
        _fake_get_factory(_FakeResponse(status_code=403)),
    )
    with pytest.raises(AccessDeniedError):
        fetch_page("https://techcrunch.com/2025/10/26/slug/")


def test_fetch_page_maps_404(monkeypatch):
    import requests
    monkeypatch.setattr(
        requests, "get",
        _fake_get_factory(_FakeResponse(status_code=404)),
    )
    with pytest.raises(PageNotFoundError):
        fetch_page("https://techcrunch.com/2025/10/26/slug/")


def test_fetch_page_maps_429(monkeypatch):
    import requests
    monkeypatch.setattr(
        requests, "get",
        _fake_get_factory(_FakeResponse(status_code=429)),
    )
    with pytest.raises(RateLimitError):
        fetch_page("https://techcrunch.com/2025/10/26/slug/")


def test_fetch_page_maps_500(monkeypatch):
    import requests
    monkeypatch.setattr(
        requests, "get",
        _fake_get_factory(_FakeResponse(status_code=500)),
    )
    with pytest.raises(NetworkError):
        fetch_page("https://techcrunch.com/2025/10/26/slug/")


def test_fetch_page_maps_timeout(monkeypatch):
    import requests
    monkeypatch.setattr(
        requests, "get",
        _fake_get_factory(raise_exc=requests.exceptions.Timeout("slow")),
    )
    with pytest.raises(RequestTimeoutError):
        fetch_page("https://techcrunch.com/2025/10/26/slug/")


def test_fetch_page_maps_connection_error(monkeypatch):
    import requests
    monkeypatch.setattr(
        requests, "get",
        _fake_get_factory(
            raise_exc=requests.exceptions.ConnectionError("down"),
        ),
    )
    with pytest.raises(NetworkError):
        fetch_page("https://techcrunch.com/2025/10/26/slug/")


def test_fetch_page_empty_body_raises(monkeypatch):
    import requests
    monkeypatch.setattr(
        requests, "get", _fake_get_factory(_FakeResponse(text="   ")),
    )
    with pytest.raises(ExtractionError):
        fetch_page("https://techcrunch.com/2025/10/26/slug/")


# ---------------------------------------------------------------------------
# Optional LIVE integration test (skipped unless RUN_LIVE_TESTS=1)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Live network test; set RUN_LIVE_TESTS=1 to enable.",
)
def test_live_fetch_one_article():
    from scraper import get_latest_articles
    articles = get_latest_articles(limit=1)
    assert articles, "expected at least one live article"
    assert articles[0].word_count >= 40
