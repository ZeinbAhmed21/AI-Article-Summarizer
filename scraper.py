"""
scraper.py — Fetching TechCrunch pages and extracting article content.

Rules followed here:
- Polite access: one request per page, sensible timeout, no retries loops,
  no anti-bot / paywall / robots circumvention.
- Never fabricate metadata. Missing fields stay None and the UI shows
  "Not available".
- Multiple fallback selectors, because website markup changes over time.

العربية: هذه الوحدة تجلب صفحة من TechCrunch وستستخرج العنوان والكاتب والتاريخ
ونص المقال. إن غيّر الموقع تصميمه، تجرب هذه الدالة أسطر بحث بديلة قبل أن تفشل.

The live network functions (`fetch_page`, `get_latest_articles`) are NOT
covered by the offline unit tests; the pure helpers are. See tests/.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from config import (
    ARTICLE_FETCH_WORKERS,
    MAX_ARTICLES,
    MAX_CANDIDATES_TO_TRY,
    MIN_ARTICLE_WORDS,
    REQUEST_HEADERS,
    REQUEST_TIMEOUT,
    SUPPORTED_DOMAINS,
)
from text_processor import (
    clean_article_text,
    count_words,
    estimate_reading_minutes,
    format_reading_time,
    has_min_words,
    paragraphs,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exceptions (specific on purpose — the UI maps each one to a friendly message)
# ---------------------------------------------------------------------------

class ScraperError(Exception):
    """Base class for every scraping problem."""


class UnsupportedURLError(ScraperError):
    """URL is not a supported TechCrunch article URL."""


class NetworkError(ScraperError):
    """Connection failed, timed out, or the server returned an error."""


class RequestTimeoutError(NetworkError):
    """The server did not answer in time."""


class AccessDeniedError(NetworkError):
    """HTTP 401/403 — access refused (blocked, forbidden, or private)."""


class PageNotFoundError(NetworkError):
    """HTTP 404 — the page does not exist."""


class RateLimitError(NetworkError):
    """HTTP 429 — too many requests; slow down."""


class ExtractionError(ScraperError):
    """Page loaded, but no usable article content could be extracted."""


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Article:
    """One scraped article. Optional fields stay None when unavailable."""
    url: str
    title: str
    content: str                       # cleaned plain text
    author: Optional[str] = None
    published: Optional[str] = None    # raw string exactly as found on page
    image_url: Optional[str] = None
    paragraphs: List[str] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        return count_words(self.content)

    @property
    def reading_minutes(self) -> float:
        return estimate_reading_minutes(self.content)

    @property
    def reading_time_label(self) -> str:
        return format_reading_time(self.reading_minutes)

    @property
    def author_label(self) -> str:
        return self.author or "Not available"

    @property
    def published_label(self) -> str:
        return self.published or "Not available"


# ---------------------------------------------------------------------------
# URL validation
# ---------------------------------------------------------------------------

# TechCrunch permalinks look like: /2025/10/26/some-article-slug/
_ARTICLE_PATH_RE = re.compile(r"^/\d{4}/\d{1,2}/\d{1,2}/[a-z0-9][a-z0-9-]+/?$")


def normalize_url(url: str) -> str:
    """Trim whitespace and add https:// when the scheme is missing."""
    url = (url or "").strip()
    if url and not re.match(r"^https?://", url, re.IGNORECASE):
        url = "https://" + url
    return url


def is_supported_article_url(url: str) -> bool:
    """True when the URL is a TechCrunch article permalink."""
    url = normalize_url(url)
    if not url:
        return False
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if (parsed.netloc or "").lower() not in SUPPORTED_DOMAINS:
        return False
    return bool(_ARTICLE_PATH_RE.match(parsed.path or ""))


def ensure_supported_article_url(url: str) -> str:
    """Return the normalized URL or raise UnsupportedURLError."""
    url = normalize_url(url)
    if not is_supported_article_url(url):
        raise UnsupportedURLError(
            "Only TechCrunch article links are supported, for example: "
            "https://techcrunch.com/2025/10/26/article-slug/"
        )
    return url


# ---------------------------------------------------------------------------
# Network layer
# ---------------------------------------------------------------------------

def fetch_page(url: str, timeout: int = REQUEST_TIMEOUT,
               session: Optional[requests.Session] = None) -> str:
    """GET a page and return its HTML text. Raises NetworkError variants."""
    headers = dict(REQUEST_HEADERS)
    getter = session.get if session is not None else requests.get
    try:
        response = getter(url, headers=headers, timeout=timeout)
    except requests.exceptions.Timeout as exc:
        logger.warning("Timeout fetching %s: %s", url, exc)
        raise RequestTimeoutError(
            f"The request to {url} timed out after {timeout} seconds."
        ) from exc
    except requests.exceptions.RequestException as exc:
        logger.warning("Connection error fetching %s: %s", url, exc)
        raise NetworkError(
            f"Could not connect to {url}. Check your internet connection "
            "and try again."
        ) from exc

    status = response.status_code
    if status in (401, 403):
        raise AccessDeniedError(
            f"The site refused the request (HTTP {status}) for {url}. "
            "It may be blocking automated access; try again later or open "
            "the page manually in your browser."
        )
    if status == 404:
        raise PageNotFoundError(f"Page not found (HTTP 404): {url}")
    if status == 429:
        retry_after = ""
        headers = getattr(response, "headers", None) or {}
        hint = headers.get("Retry-After")
        if hint and str(hint).strip().isdigit():
            retry_after = f" Suggested wait: {int(hint)} seconds."
        raise RateLimitError(
            "Too many requests (HTTP 429). Please wait a moment and retry."
            + retry_after
        )
    if status >= 500:
        raise NetworkError(
            f"The server had a problem (HTTP {status}). Please retry shortly."
        )
    if status != 200:
        raise NetworkError(f"Unexpected HTTP status {status} for {url}.")

    html = response.text or ""
    if not html.strip():
        raise ExtractionError(f"The server returned an empty page for {url}.")
    return html


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def discover_article_links(html: str, base_url: str = "https://techcrunch.com/",
                           limit: int = MAX_CANDIDATES_TO_TRY) -> List[str]:
    """Find unique TechCrunch article permalinks inside a page (e.g. homepage).

    Note: this returns the first `limit` valid links in page order. It does
    NOT guarantee they are the chronologically newest articles — that depends
    on the source site's own ordering.
    """
    del base_url  # kept for signature clarity / future relative-URL support
    soup = BeautifulSoup(html, "lxml")
    seen = set()
    results: List[str] = []
    for anchor in soup.find_all("a", href=True):
        href = normalize_url(anchor["href"])
        if href in seen or not is_supported_article_url(href):
            continue
        seen.add(href)
        results.append(href)
        if len(results) >= limit:
            break
    return results


# ---------------------------------------------------------------------------
# Metadata extraction
# ---------------------------------------------------------------------------

def _meta_content(soup: BeautifulSoup, **attrs) -> Optional[str]:
    tag = soup.find("meta", attrs=attrs)
    if tag and tag.get("content"):
        value = clean_article_text(tag["content"]).strip()
        return value or None
    return None


def extract_title(soup: BeautifulSoup) -> Optional[str]:
    """og:title -> <h1> -> <title>, cleaned of site-name suffixes."""
    title = _meta_content(soup, property="og:title")
    if not title and soup.h1:
        title = clean_article_text(soup.h1.get_text(" ", strip=True)) or None
    if not title and soup.title:
        title = clean_article_text(soup.title.get_text(" ", strip=True)) or None
    if title:
        # Remove common " | TechCrunch" style suffixes without inventing text.
        title = re.split(r"\s+[|–—-]\s+TechCrunch\s*$", title, maxsplit=1)[0].strip()
    return title or None


def extract_author(soup: BeautifulSoup) -> Optional[str]:
    author = (
        _meta_content(soup, name="author")
        or _meta_content(soup, property="article:author")
    )
    if not author:
        tag = soup.find("meta", attrs={"name": "sailthru.author"})
        if tag and tag.get("content"):
            author = clean_article_text(tag["content"]).strip() or None
    if author:
        return author
    node = (
        soup.select_one("a[rel='author']")
        or soup.select_one("[class*='author'] a")
        or soup.select_one("[itemprop='author']")
    )
    if node:
        text = clean_article_text(node.get_text(" ", strip=True))
        return text or None
    return None


def extract_date(soup: BeautifulSoup) -> Optional[str]:
    date = (
        _meta_content(soup, property="article:published_time")
        or _meta_content(soup, name="publish-date")
        or _meta_content(soup, name="date")
    )
    if date:
        return date
    node = soup.find("time") or soup.select_one("[itemprop='datePublished']")
    if node:
        return node.get("datetime") or clean_article_text(
            node.get_text(" ", strip=True)
        ) or None
    return None


def extract_image(soup: BeautifulSoup) -> Optional[str]:
    image = _meta_content(soup, property="og:image")
    if image and image.startswith(("http://", "https://")):
        return image
    return None


# ---------------------------------------------------------------------------
# Body extraction
# ---------------------------------------------------------------------------

# Ordered by confidence; first selector that yields enough text wins.
_BODY_SELECTORS = [
    "div.article-content__content",
    "div.article-content",
    "div.tc-article-content",
    "[itemprop='articleBody']",
    "article div.entry-content",
    "div.entry-content",
    "div.article-body",
    "article",
]

_MIN_PARAGRAPH_WORDS = 4   # skips "Related:", cookie text, one-word junk


def extract_paragraphs(soup: BeautifulSoup) -> List[str]:
    """Extract cleaned article paragraphs using fallback selectors."""
    for selector in _BODY_SELECTORS:
        container = soup.select_one(selector)
        if container is None:
            continue
        raw = [p.get_text(" ", strip=True) for p in container.find_all("p")]
        cleaned = [clean_article_text(p) for p in raw]
        kept = [p for p in cleaned if count_words(p) >= _MIN_PARAGRAPH_WORDS]
        if kept:
            return kept
    return []


def build_article(html: str, url: str) -> Article:
    """Build an Article from HTML. Raises ExtractionError when unusable."""
    soup = BeautifulSoup(html, "lxml")
    title = extract_title(soup)
    if not title:
        raise ExtractionError(
            "The page loaded, but no article title could be found. The site's "
            "layout may have changed."
        )

    paras = extract_paragraphs(soup)
    content = "\n\n".join(paras)
    if not content:
        raise ExtractionError(
            "No article text could be extracted. The page may not be an "
            "article, may be empty, or the site's layout may have changed."
        )
    if not has_min_words(content, MIN_ARTICLE_WORDS):
        raise ExtractionError(
            f"Extracted text is too short ({count_words(content)} words) to "
            "summarize. This is probably not a full article."
        )

    return Article(
        url=url,
        title=title,
        content=content,
        author=extract_author(soup),
        published=extract_date(soup),
        image_url=extract_image(soup),
        paragraphs=paragraphs(content),
    )


def fetch_article(url: str, timeout: int = REQUEST_TIMEOUT,
                  session: Optional[requests.Session] = None) -> Article:
    """Validate URL, fetch it, and extract the article."""
    url = ensure_supported_article_url(url)
    html = fetch_page(url, timeout=timeout, session=session)
    return build_article(html, url)


# ---------------------------------------------------------------------------
# High-level: article library
# ---------------------------------------------------------------------------

def get_latest_articles(
    limit: int = MAX_ARTICLES,
    timeout: int = REQUEST_TIMEOUT,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> List[Article]:
    """Retrieve up to `limit` valid TechCrunch articles.

    Strategy: load the homepage, collect candidate article links in page
    order, then fetch them CONCURRENTLY (a small worker pool keeps it fast
    while staying polite) until `limit` valid articles exist. Individual
    failures are logged and skipped; if nothing at all can be extracted,
    ExtractionError is raised.
    """
    from concurrent.futures import ThreadPoolExecutor

    notify = progress_callback or (lambda _msg: None)
    notify("Loading the TechCrunch homepage…")
    homepage_html = fetch_page("https://techcrunch.com/", timeout=timeout)

    links = discover_article_links(homepage_html)
    if not links:
        raise ExtractionError(
            "No article links were found on the TechCrunch homepage. "
            "The site layout may have changed — try again later or use "
            "the Custom URL tab with a direct article link."
        )

    candidates = links[:MAX_CANDIDATES_TO_TRY]
    notify(f"Fetching up to {limit} articles…")

    def _try(link: str) -> Optional[Article]:
        try:
            return fetch_article(link, timeout=timeout)
        except ScraperError as exc:
            # One broken candidate should not kill the whole library.
            logger.info("Skipped candidate %s: %s", link, exc)
            return None

    workers = max(1, min(ARTICLE_FETCH_WORKERS, len(candidates)))
    if workers == 1:
        fetched = [_try(link) for link in candidates]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # pool.map preserves the original link order.
            fetched = list(pool.map(_try, candidates))

    articles = [a for a in fetched if a is not None][:limit]

    if not articles:
        raise ExtractionError(
            "Article links were found, but none of them could be extracted. "
            "Try Refresh, or paste a direct article link in the Custom URL tab."
        )
    return articles
