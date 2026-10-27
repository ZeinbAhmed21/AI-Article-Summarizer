"""
app.py — Streamlit UI for the AI Article Summarizer (Rose & Burgundy theme).

This file contains ONLY UI and application flow. Network work lives in
scraper.py, text work in text_processor.py, model inference in summarizer.py
and file exports in exporter.py.

العربية: هذا ملف الواجهة فقط. هو "المطبخ visible" للمستخدم: الأزرار، البطاقات،
لوحة المقال، ولوحة الملخّص. كل المنطق الثقيل موجود في ملفات أخرى.

Run with:  python -m streamlit run app.py
"""

from __future__ import annotations

import html
import logging
import threading

import streamlit as st

from config import (
    APP_NAME,
    APP_SUBTITLE,
    APP_VERSION,
    COLORS,
    DARK_COLORS,
    DEFAULT_PRESET,
    LOG_LEVEL,
    MAX_ARTICLES,
    MODEL_NAME,
    PAGE_ICON,
    SUMMARY_PRESET_ORDER,
    SUMMARY_PRESETS,
    TAGLINE,
)
from exporter import ExportError, build_docx, build_txt, safe_filename
from scraper import (
    AccessDeniedError,
    Article,
    ExtractionError,
    NetworkError,
    PageNotFoundError,
    RateLimitError,
    RequestTimeoutError,
    ScraperError,
    UnsupportedURLError,
    fetch_article,
    get_latest_articles,
    is_supported_article_url,
)
from summarizer import (
    ModelLoadError,
    SummarizationError,
    SummaryResult,
    get_summarizer,
)
from text_processor import compression_ratio, format_reading_time

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

NAV_OPTIONS = ["Home", "Latest Articles", "Custom URL", "Settings / About"]

st.set_page_config(
    page_title=APP_NAME,
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ===========================================================================
# Session state
# ===========================================================================

def init_state() -> None:
    defaults = {
        "nav": "Home",
        "dark": False,
        "preset": DEFAULT_PRESET,
        "articles": None,            # None = not fetched yet
        "articles_error": None,
        "active_article": None,      # Article object
        "summary": None,             # {"url": str, "result": SummaryResult}
        "custom_status": None,       # ("success"|"error", message)
        "search": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


@st.cache_resource(show_spinner=False)
def _cached_summarizer():
    """One shared model instance per Streamlit process (resource cache)."""
    return get_summarizer()


def _preload_model() -> None:
    """Load the model in a background thread (never touches Streamlit UI)."""
    try:
        _cached_summarizer().load()
        logger.info("Model warmed up in the background — ready for summaries")
    except Exception as exc:
        # Not fatal: the Generate button will retry and show a friendly error.
        logger.warning("Background model preload failed: %s", exc)


def maybe_preload_model() -> None:
    """Start the one-time model warm-up while the user is still browsing.

    Speed impact: by the time the reader picks an article and clicks
    Generate Summary, the model is usually already in memory.
    """
    if st.session_state.get("model_preload_started"):
        return
    try:
        summarizer = _cached_summarizer()
    except Exception:                                   # pragma: no cover
        return
    if summarizer.is_loaded:
        return
    st.session_state["model_preload_started"] = True
    threading.Thread(
        target=_preload_model, daemon=True, name="model-preload"
    ).start()


# ===========================================================================
# Theme + CSS design system
# ===========================================================================

def build_css(palette: dict) -> str:
    """Return the full Rose & Burgundy stylesheet for the given palette."""
    c = palette
    return f"""
    <style>
    :root {{
        --rb-bg: {c['background']};
        --rb-sidebar: {c['sidebar_bg']};
        --rb-burgundy: {c['burgundy']};
        --rb-burgundy-dark: {c['burgundy_dark']};
        --rb-rose: {c['rose']};
        --rb-pale: {c['pale_rose']};
        --rb-card: {c['card_bg']};
        --rb-text: {c['text']};
        --rb-muted: {c['text_muted']};
        --rb-border: {c['border']};
        --rb-error: {c['error']};
        --rb-shadow: 0 2px 10px rgba(84, 35, 56, 0.07);
        --rb-font: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}

    /* ---------- global surfaces ---------- */
    .stApp {{
        background: var(--rb-bg);
        font-family: var(--rb-font);
        color: var(--rb-text);
    }}
    [data-testid="stSidebar"] {{
        background: var(--rb-sidebar);
        border-right: 1px solid var(--rb-border);
    }}
    [data-testid="stHeader"] {{
        background: transparent;
    }}

    /* ---------- brand ---------- */
    .rb-brand {{ padding: 4px 2px 10px 2px; }}
    .rb-brand-icon {{
        display: inline-flex; align-items: center; justify-content: center;
        width: 40px; height: 40px; border-radius: 12px;
        background: var(--rb-burgundy); color: #FFFFFF;
        font-size: 20px; margin-right: 10px;
    }}
    .rb-brand-name {{
        display: inline-block; vertical-align: middle;
        font-size: 17px; font-weight: 700; color: var(--rb-burgundy-dark);
        line-height: 1.2;
    }}
    .rb-brand-sub {{
        display: block; font-size: 12px; color: var(--rb-muted);
        letter-spacing: 0.4px; margin-top: 2px;
    }}
    .rb-side-label {{
        font-size: 11px; font-weight: 700; text-transform: uppercase;
        letter-spacing: 1px; color: var(--rb-muted); margin: 14px 0 4px 0;
    }}

    /* ---------- header ---------- */
    .rb-page-title {{
        font-size: 26px; font-weight: 700; color: var(--rb-burgundy-dark);
        margin: 0 0 2px 0;
    }}
    .rb-page-sub {{ font-size: 13px; color: var(--rb-muted); margin: 0; }}
    .rb-model-pill {{
        display: inline-block; font-size: 12px; color: var(--rb-burgundy-dark);
        background: var(--rb-pale); border: 1px solid var(--rb-border);
        border-radius: 999px; padding: 4px 12px; margin-top: 4px;
    }}

    /* ---------- cards ---------- */
    .rb-card {{
        background: var(--rb-card);
        border: 1px solid var(--rb-border);
        border-radius: 16px;
        padding: 16px;
        box-shadow: var(--rb-shadow);
        min-height: 240px;
        transition: box-shadow 0.15s ease;
    }}
    .rb-card.rb-card-selected {{
        border: 2px solid var(--rb-burgundy);
        background: linear-gradient(180deg, var(--rb-pale) 0%, var(--rb-card) 55%);
    }}
    .rb-card-title {{
        font-size: 15px; font-weight: 700; color: var(--rb-text);
        line-height: 1.35; margin: 8px 0 8px 0;
        display: -webkit-box; -webkit-line-clamp: 3;
        -webkit-box-orient: vertical; overflow: hidden;
    }}
    .rb-card-selected .rb-card-title {{ color: var(--rb-burgundy-dark); }}
    .rb-chip-row {{ margin-top: 8px; }}
    .rb-chip {{
        display: inline-block; font-size: 11.5px; color: var(--rb-burgundy-dark);
        background: var(--rb-pale); border: 1px solid var(--rb-border);
        border-radius: 999px; padding: 2px 10px; margin: 0 6px 6px 0;
    }}
    .rb-status {{
        font-size: 12px; font-weight: 700; color: var(--rb-burgundy);
        margin-bottom: 4px;
    }}

    /* ---------- reading panel ---------- */
    .rb-reader {{
        background: var(--rb-card); border: 1px solid var(--rb-border);
        border-radius: 16px; padding: 24px 28px; box-shadow: var(--rb-shadow);
    }}
    .rb-reader h2 {{
        font-size: 22px; line-height: 1.3; color: var(--rb-text);
        margin: 0 0 10px 0;
    }}
    .rb-scroll {{
        max-height: 480px; overflow-y: auto; padding-right: 10px;
        border-top: 1px solid var(--rb-border); margin-top: 14px; padding-top: 14px;
    }}
    .rb-scroll p {{
        font-size: 15.5px; line-height: 1.75; color: var(--rb-text);
        margin: 0 0 14px 0;
    }}

    /* ---------- summary panel ---------- */
    .rb-summary {{
        background: linear-gradient(160deg, var(--rb-pale) 0%, var(--rb-card) 78%);
        border: 1px solid var(--rb-border);
        border-left: 5px solid var(--rb-burgundy);
        border-radius: 16px; padding: 22px 26px; box-shadow: var(--rb-shadow);
    }}
    .rb-summary-head {{
        font-size: 18px; font-weight: 700; color: var(--rb-burgundy-dark);
        margin: 0 0 2px 0;
    }}
    .rb-summary-model {{ font-size: 12px; color: var(--rb-muted); margin: 0 0 12px 0; }}
    .rb-summary-text {{
        font-size: 16px; line-height: 1.8; color: var(--rb-text);
        background: var(--rb-card); border: 1px solid var(--rb-border);
        border-radius: 12px; padding: 18px 20px; margin-top: 10px;
    }}
    .rb-note {{
        font-size: 12.5px; color: var(--rb-muted); line-height: 1.6;
        background: var(--rb-pale); border: 1px solid var(--rb-border);
        border-radius: 10px; padding: 10px 14px; margin-top: 12px;
    }}

    /* ---------- empty / error states ---------- */
    .rb-empty {{
        background: var(--rb-pale); border: 1px dashed var(--rb-border);
        border-radius: 16px; padding: 40px 28px; text-align: center;
    }}
    .rb-empty-title {{ font-size: 17px; font-weight: 700; color: var(--rb-burgundy-dark); }}
    .rb-empty-text {{ font-size: 13.5px; color: var(--rb-muted); margin-top: 6px; }}

    /* ---------- steps (home page) ---------- */
    .rb-step {{
        background: var(--rb-card); border: 1px solid var(--rb-border);
        border-radius: 14px; padding: 16px 18px; box-shadow: var(--rb-shadow);
        height: 100%;
    }}
    .rb-step-num {{
        display: inline-flex; align-items: center; justify-content: center;
        width: 26px; height: 26px; border-radius: 8px;
        background: var(--rb-burgundy); color: #fff; font-size: 13px;
        font-weight: 700; margin-right: 8px;
    }}
    .rb-step-title {{ display: inline-block; font-weight: 700; font-size: 14px; color: var(--rb-text); }}
    .rb-step-text {{ font-size: 13px; color: var(--rb-muted); margin-top: 8px;
        line-height: 1.6; overflow-wrap: normal; word-break: normal; }}

    /* ---------- native widget polish ---------- */
    [data-testid="stRadio"] div[role="radiogroup"] {{
        background: var(--rb-card); border: 1px solid var(--rb-border);
        border-radius: 12px; padding: 6px 8px; gap: 2px;
    }}
    [data-testid="stButton"] button, [data-testid="stDownloadButton"] button {{
        border-radius: 10px; font-weight: 600; border: 1px solid var(--rb-border);
        color: var(--rb-text); background: var(--rb-card);
        transition: all 0.15s ease; width: 100%;
    }}
    [data-testid="stButton"] button[kind="primary"],
    [data-testid="stDownloadButton"] button[kind="primary"] {{
        background: var(--rb-burgundy); border-color: var(--rb-burgundy); color: #FFFFFF;
    }}
    [data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover {{
        border-color: var(--rb-burgundy); color: var(--rb-burgundy-dark);
        box-shadow: var(--rb-shadow);
    }}
    [data-testid="stButton"] button[kind="primary"]:hover {{
        background: var(--rb-burgundy-dark); color: #FFFFFF;
    }}
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {{
        border-radius: 10px; border: 1px solid var(--rb-border);
        background: var(--rb-card); color: var(--rb-text);
    }}
    [data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus {{
        border-color: var(--rb-burgundy); box-shadow: 0 0 0 2px rgba(166, 61, 98, 0.15);
    }}
    [data-testid="stExpander"] {{
        background: var(--rb-card); border: 1px solid var(--rb-border);
        border-radius: 12px;
    }}
    [data-testid="stMetric"] {{
        background: var(--rb-card); border: 1px solid var(--rb-border);
        border-radius: 12px; padding: 10px 14px;
    }}

    /* ---------- narrow viewports: stack comfortably ---------- */
    @media (max-width: 800px) {{
        .rb-page-title {{ font-size: 22px; }}
        .rb-card {{ min-height: unset; }}
        .rb-reader {{ padding: 18px 16px; }}
        .rb-summary {{ padding: 18px 16px; }}
        .rb-scroll p {{ font-size: 15px; }}
    }}
    </style>
    """ + (
        """
    <style>
    /* Dark-mode readability: Streamlit's config.toml theme is light, so
       native widget text needs explicit overrides when the dark palette
       is active. !important is required to beat Streamlit's emotion
       classes; only generic p/li and widget-label spans are targeted so
       custom Rose & Burgundy chips keep their colors. */
    .stApp p, .stApp li {
        color: var(--rb-text) !important;
    }
    [data-testid="stCaptionContainer"] {
        color: var(--rb-muted) !important;
    }
    [data-testid="stRadio"] label span,
    [data-testid="stRadio"] label p,
    [data-testid="stCheckbox"] label span,
    [data-testid="stCheckbox"] label p,
    [data-testid="stToggle"] label span,
    [data-testid="stToggle"] label p {
        color: var(--rb-text) !important;
    }
    [data-testid="stMetric"] label {
        color: var(--rb-muted) !important;
    }
    [data-testid="stExpander"] summary {
        color: var(--rb-text) !important;
    }
    </style>
    """ if palette is DARK_COLORS else ""
    )


palette = DARK_COLORS if st.session_state.dark else COLORS
st.markdown(build_css(palette), unsafe_allow_html=True)


# ===========================================================================
# Small helpers
# ===========================================================================

def esc(value) -> str:
    """HTML-escape untrusted scraped text before rendering."""
    return html.escape(str(value), quote=True)


def friendly_error(exc: Exception) -> str:
    """Map exceptions to user-friendly messages (no stack traces)."""
    if isinstance(exc, UnsupportedURLError):
        return (
            "That link is not a supported TechCrunch article. Example "
            "format: https://techcrunch.com/2025/10/26/article-slug/"
        )
    if isinstance(exc, RequestTimeoutError):
        return "The request timed out. Check your connection and try again."
    if isinstance(exc, AccessDeniedError):
        return (
            "The site refused the automated request (access denied). It may "
            "be blocking bots — wait a bit and retry, or open the page in "
            "your browser instead."
        )
    if isinstance(exc, PageNotFoundError):
        return "Page not found (404). The link may be wrong or outdated."
    if isinstance(exc, RateLimitError):
        return "Too many requests (429). Please wait a moment and retry."
    if isinstance(exc, (NetworkError,)):
        return f"Network problem: {exc}"
    if isinstance(exc, ExtractionError):
        return str(exc)
    if isinstance(exc, ModelLoadError):
        return str(exc)
    if isinstance(exc, SummarizationError):
        return str(exc)
    logger.exception("Unhandled error", exc_info=exc)
    return (
        "Something went wrong while processing your request. "
        "See the terminal running Streamlit for detailed logs."
    )


def read_time_label(text: str) -> str:
    return format_reading_time(text) if text else "1 min read"


# ===========================================================================
# Sidebar
# ===========================================================================

def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            '<div class="rb-brand">'
            '<span class="rb-brand-icon">✦</span>'
            f'<span class="rb-brand-name">{esc(APP_NAME)}'
            f'<span class="rb-brand-sub">{esc(APP_SUBTITLE)}</span>'
            '</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="rb-side-label">Navigate</div>',
                    unsafe_allow_html=True)
        st.radio(
            "Navigate",
            NAV_OPTIONS,
            key="nav",
            label_visibility="collapsed",
        )

        st.markdown('<div class="rb-side-label">Summary length</div>',
                    unsafe_allow_html=True)
        st.radio(
            "Summary length",
            SUMMARY_PRESET_ORDER,
            key="preset",
            format_func=lambda p: f"{p}  ·  {SUMMARY_PRESETS[p]['hint']}",
            label_visibility="collapsed",
        )
        st.caption(
            "Word counts are approximate — abstractive models choose their "
            "own exact length inside these safe limits."
        )

        st.markdown('<div class="rb-side-label">Export formats</div>',
                    unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        col1.checkbox("TXT", key="export_txt", value=True)
        col2.checkbox("DOCX", key="export_docx", value=True)

        st.markdown(
            f"""
            <div class="rb-side-label">Built with</div>
            <div style="font-size:12px;color:var(--rb-muted);line-height:1.9;">
                Python · BeautifulSoup<br>
                Hugging Face BART · Streamlit<br>
                <span style="opacity:.75;">v{esc(APP_VERSION)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# Header
# ===========================================================================

def render_header(title: str, subtitle: str, show_refresh: bool = False,
                  show_search: bool = False) -> None:
    # Model status: cheap check (does not load the model).
    try:
        model_state = ("loaded in memory"
                       if _cached_summarizer().is_loaded
                       else "loads on first summary")
    except Exception:                                   # pragma: no cover
        model_state = "unavailable"
    left, right = st.columns([4, 3], vertical_alignment="center")
    with left:
        st.markdown(
            f'<div class="rb-page-title">{esc(title)}</div>'
            f'<div class="rb-page-sub">{esc(subtitle)}</div>'
            f'<span class="rb-model-pill">Source: TechCrunch · '
            f'Model: {esc(MODEL_NAME)} · {esc(model_state)}</span>',
            unsafe_allow_html=True,
        )
    with right:
        if hasattr(st, "toggle"):
            st.toggle("Dark mode", key="dark",
                      value=st.session_state.dark)
        else:                                    # pragma: no cover
            label = "🌙 Dark" if not st.session_state.dark else "☀️ Light"
            if st.button(label, key="theme_btn"):
                st.session_state.dark = not st.session_state.dark
                st.rerun()
        if show_search:
            st.text_input(
                "Search articles",
                key="search",
                placeholder="Filter articles by title…",
                label_visibility="collapsed",
            )
        if show_refresh:
            if st.button("↻ Refresh articles", key="refresh_btn",
                         use_container_width=True):
                st.session_state.articles = None
                st.session_state.articles_error = None
                load_articles(force=True)


# ===========================================================================
# Article loading
# ===========================================================================

def load_articles(force: bool = False) -> None:
    """Fetch the article library into session state (with error capture)."""
    if force or st.session_state.articles is None:
        try:
            with st.spinner("Fetching articles from TechCrunch…"):
                st.session_state.articles = get_latest_articles(
                    limit=MAX_ARTICLES,
                    progress_callback=lambda m: logger.info("scraper: %s", m),
                )
            st.session_state.articles_error = None
        except ScraperError as exc:
            st.session_state.articles = []
            st.session_state.articles_error = friendly_error(exc)


def select_article(article: Article) -> None:
    st.session_state.active_article = article
    st.session_state.summary = None


def clear_selection() -> None:
    st.session_state.active_article = None
    st.session_state.summary = None


# ===========================================================================
# Rendering blocks
# ===========================================================================

def render_article_card(article: Article, selected: bool, column) -> None:
    with column:
        image_html = ""
        if article.image_url and article.image_url.startswith("http"):
            image_html = (
                f'<img src="{esc(article.image_url)}" alt="" '
                'style="width:100%;height:130px;object-fit:cover;'
                'border-radius:10px;border:1px solid var(--rb-border);" '
                'loading="lazy" onerror="this.style.display=\'none\'">'
            )
        status = ('<div class="rb-status">✓ Currently selected</div>'
                  if selected else "")
        # NOTE: lines are concatenated on one level (no indented blank lines)
        # so Markdown never mistakes the HTML for an indented code block.
        st.markdown(
            f'<div class="rb-card{" rb-card-selected" if selected else ""}">'
            + status
            + image_html
            + f'<div class="rb-card-title">{esc(article.title)}</div>'
            + '<div class="rb-chip-row">'
            + f'<span class="rb-chip">✍ {esc(article.author_label)}</span>'
            + f'<span class="rb-chip">🗓 {esc(article.published_label[:10])}</span>'
            + f'<span class="rb-chip">⏱ {esc(article.reading_time_label)}</span>'
            + '</div>'
            + '</div>',
            unsafe_allow_html=True,
        )
        button_label = "✓ Selected" if selected else "Read & Summarize"
        if st.button(
            button_label,
            key=f"pick::{article.url}",
            type="primary" if not selected else "secondary",
            disabled=selected,
            use_container_width=True,
        ):
            select_article(article)
            st.rerun()


def render_library() -> None:
    load_articles()

    if st.session_state.articles_error:
        st.markdown(
            '<div class="rb-empty"><div class="rb-empty-title">'
            'Could not load the article library</div></div>',
            unsafe_allow_html=True,
        )
        st.error(st.session_state.articles_error)
        col1, col2, _ = st.columns([1, 1, 3])
        if col1.button("Retry", type="primary"):
            st.session_state.articles = None
            st.session_state.articles_error = None
            st.rerun()
        if col2.button("Open Custom URL tab"):
            st.session_state.nav_request = "Custom URL"
            st.rerun()
        return

    articles = st.session_state.articles or []
    if not articles:
        st.markdown(
            '<div class="rb-empty">'
            '<div class="rb-empty-title">No articles available</div>'
            '<div class="rb-empty-text">Press “Refresh articles” or paste a '
            'direct TechCrunch link in the Custom URL tab.</div></div>',
            unsafe_allow_html=True,
        )
        return

    query = (st.session_state.search or "").strip().lower()
    if query:
        articles = [a for a in articles if query in a.title.lower()]
        if not articles:
            st.info(f'No articles match “{st.session_state.search}”.')
            return

    st.markdown("### Article library")
    st.caption(
        "Candidates retrieved from the TechCrunch homepage (first valid "
        "links found, in page order — not guaranteed to be the newest)."
    )
    columns = st.columns(len(articles))
    for article, column in zip(articles, columns):
        selected = (
            st.session_state.active_article is not None
            and st.session_state.active_article.url == article.url
        )
        render_article_card(article, selected, column)


def render_reader(article: Article) -> None:
    paras = article.paragraphs or [p for p in article.content.split("\n\n") if p]
    body_html = "".join(f"<p>{esc(p)}</p>" for p in paras[:60])
    image_html = ""
    if article.image_url and article.image_url.startswith("http"):
        image_html = (
            f'<img src="{esc(article.image_url)}" alt="" '
            'style="width:100%;max-height:280px;object-fit:cover;'
            'border-radius:12px;border:1px solid var(--rb-border);'
            'margin:10px 0 4px 0;" loading="lazy" '
            'onerror="this.style.display=\'none\'">'
        )
    # Concatenated single-line pieces: indented multi-line strings would be
    # parsed as Markdown code blocks when a blank line appears inside.
    st.markdown(
        '<div class="rb-reader">'
        f'<h2>{esc(article.title)}</h2>'
        '<div class="rb-chip-row">'
        f'<span class="rb-chip">✍ {esc(article.author_label)}</span>'
        f'<span class="rb-chip">🗓 {esc(article.published_label)}</span>'
        f'<span class="rb-chip">⏱ {esc(article.reading_time_label)}</span>'
        f'<span class="rb-chip">📝 {article.word_count:,} words</span>'
        '</div>'
        + image_html
        + f'<div class="rb-scroll">{body_html}</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'[Open original article ↗]({esc(article.url)})',
    )


def _stats_row(result: SummaryResult) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Summary words", f"{result.summary_words:,}")
    c2.metric("Original words", f"{result.original_words:,}")
    c3.metric("Compression ratio", result.ratio_label,
              help="Summary size ÷ original size. Lower = more compressed.")
    c4.metric("Chunks processed", f"{result.num_chunks} · {result.passes} pass(es)")


def _download_buttons(article: Article, result: SummaryResult) -> None:
    formats = []
    if st.session_state.get("export_txt", True):
        formats.append("txt")
    if st.session_state.get("export_docx", True):
        formats.append("docx")
    if not formats:
        st.info("Enable TXT or DOCX in the sidebar to enable downloads.")
        return

    columns = st.columns(len(formats))
    for column, fmt in zip(columns, formats):
        with column:
            if fmt == "txt":
                payload = build_txt(
                    title=article.title, url=article.url,
                    summary=result.summary, author=article.author,
                    published=article.published,
                    original_words=result.original_words,
                    summary_words=result.summary_words,
                    num_chunks=result.num_chunks,
                    model_name=result.model_name,
                )
                column.download_button(
                    "⬇ Download TXT", data=payload.encode("utf-8"),
                    file_name=safe_filename(article.title, "txt"),
                    mime="text/plain", use_container_width=True,
                )
            else:
                try:
                    payload = build_docx(
                        title=article.title, url=article.url,
                        summary=result.summary, author=article.author,
                        published=article.published,
                        original_words=result.original_words,
                        summary_words=result.summary_words,
                        num_chunks=result.num_chunks,
                        model_name=result.model_name,
                    )
                    column.download_button(
                        "⬇ Download DOCX", data=payload,
                        file_name=safe_filename(article.title, "docx"),
                        mime=(
                            "application/vnd.openxmlformats-officedocument."
                            "wordprocessingml.document"
                        ),
                        use_container_width=True,
                    )
                except ExportError as exc:
                    column.error(str(exc))


def render_summary_panel(article: Article) -> None:
    preset = st.session_state.preset
    saved = st.session_state.summary
    same_article = saved is not None and saved["url"] == article.url

    st.markdown(
        '<div class="rb-summary">'
        '<div class="rb-summary-head">AI Summary</div>'
        f'<div class="rb-summary-model">{esc(MODEL_NAME)} · '
        f'{esc(preset)} length ({esc(SUMMARY_PRESETS[preset]["hint"])})'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    if same_article:
        result: SummaryResult = saved["result"]
        st.markdown(
            f'<div class="rb-summary-text">{esc(result.summary)}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Generated in {result.elapsed_seconds}s on {result.device}. "
            f"Ratio = summary words ÷ original words "
            f"({result.summary_words} ÷ {result.original_words})."
        )
        _stats_row(result)
        _download_buttons(article, result)
        if st.button("Generate again (new summary)", key="regen_btn"):
            st.session_state.summary = None
            st.rerun()
        st.caption(
            "⚠ Abstractive AI summaries can omit details or occasionally "
            "misstate facts — verify important information using the source "
            "link above."
        )
        return

    st.info(
        "Press the button to summarize this article. Nothing runs "
        "automatically, and results stay here while you download or browse."
    )
    if st.button(
        f"✦ Generate Summary  ({preset} length)",
        key="generate_btn", type="primary",
    ):
        progress = st.empty()
        try:
            with st.spinner("Loading the AI model and generating…"):
                result = _cached_summarizer().summarize(
                    article.content,
                    preset=preset,
                    progress_callback=lambda msg: progress.caption(msg),
                )
            progress.empty()
            st.session_state.summary = {"url": article.url, "result": result}
            st.rerun()
        except (SummarizationError, MemoryError) as exc:
            progress.empty()
            st.error(friendly_error(exc))
        except Exception as exc:                     # safety net, logged
            progress.empty()
            logger.exception("Summarization crashed")
            st.error(friendly_error(exc))


def render_active_article() -> None:
    article = st.session_state.active_article
    if article is None:
        return
    st.divider()
    left, right = st.columns([3, 2])
    with left:
        render_reader(article)
    with right:
        render_summary_panel(article)
        if st.button("Clear selection", key="clear_btn"):
            clear_selection()
            st.rerun()


# ===========================================================================
# Pages
# ===========================================================================

def page_home() -> None:
    render_header(APP_NAME, TAGLINE)
    st.markdown(
        """
        <div class="rb-note" style="font-size:14px;margin-bottom:18px;">
        This app reads TechCrunch articles, cleans their text, and summarizes
        them with a pretrained Hugging Face BART model — right on your machine.
        <b>Read less. Understand more.</b>
        </div>
        """,
        unsafe_allow_html=True,
    )
    steps = [
        ("1", "Browse", "Pick one of up to three TechCrunch articles fetched "
                        "from the homepage, or paste your own article link."),
        ("2", "Read", "See the full cleaned article with author, date and "
                      "reading time."),
        ("3", "Summarize", "BART generates an abstractive summary. Long "
                           "articles are chunked on token boundaries first."),
        ("4", "Verify", "Every summary links back to the original article so "
                        "you can check the facts."),
        ("5", "Export", "Download the summary as TXT or DOCX."),
    ]
    steps_top = steps[:3]
    steps_bottom = steps[3:]
    for step_rows in (steps_top, steps_bottom):
        columns = st.columns(len(step_rows))
        for column, (num, title, text) in zip(columns, step_rows):
            with column:
                st.markdown(
                    f'<div class="rb-step"><span class="rb-step-num">{num}</span>'
                    f'<span class="rb-step-title">{esc(title)}</span>'
                    f'<div class="rb-step-text">{esc(text)}</div></div>',
                    unsafe_allow_html=True,
                )
    st.caption(
        "First-time note: the BART model (~1.6 GB) downloads automatically "
        "the first time you press Generate Summary — internet required, then "
        "cached. CPU works; the first summary is the slowest."
    )
    c1, c2 = st.columns(2)
    if c1.button("Browse Latest Articles →", type="primary",
                 use_container_width=True):
        st.session_state.nav_request = "Latest Articles"
        st.rerun()
    if c2.button("Summarize a Custom URL →", use_container_width=True):
        st.session_state.nav_request = "Custom URL"
        st.rerun()


def page_latest() -> None:
    render_header(
        "Latest Articles",
        "Select an article to read and summarize.",
        show_refresh=True,
        show_search=True,
    )
    render_library()
    render_active_article()


def page_custom_url() -> None:
    render_header("Custom URL", "Load any supported TechCrunch article link.")
    st.text_input(
        "TechCrunch article URL",
        key="custom_url_input",
        placeholder="https://techcrunch.com/2025/10/26/article-slug/",
    )
    if st.button("Load Article", type="primary", key="load_url_btn"):
        url = (st.session_state.get("custom_url_input") or "").strip()
        if not url:
            st.session_state.custom_status = (
                "error", "Please paste a URL first.")
        elif not is_supported_article_url(url):
            st.session_state.custom_status = (
                "error",
                "Unsupported URL. Only TechCrunch article permalinks work, "
                "for example: https://techcrunch.com/2025/10/26/article-slug/",
            )
        else:
            try:
                article = fetch_article(url)
                select_article(article)
                st.session_state.custom_status = (
                    "success", f"Loaded: {article.title}")
            except ScraperError as exc:
                st.session_state.custom_status = ("error", friendly_error(exc))
            except Exception as exc:              # safety net, logged
                logger.exception("Custom URL load crashed")
                st.session_state.custom_status = ("error", friendly_error(exc))
            st.rerun()
    # Persistent feedback (survives later reruns, e.g. continued typing).
    status = st.session_state.get("custom_status")
    if isinstance(status, tuple) and status[0] == "error":
        st.error(status[1])
    elif isinstance(status, tuple) and status[0] == "success":
        st.success(status[1])
    st.caption(
        "Note: this project respects website access rules — no paywall or "
        "anti-bot bypassing. Sites can also change their HTML layout, which "
        "may break extraction until selectors are updated."
    )
    render_active_article()


def page_settings() -> None:
    render_header("Settings & About", "How the app works — and its limits.")
    st.markdown("### About this project")
    st.markdown(
        f"""
**Problem:** long technology news articles take time to read.

**Solution:** this app scrapes the article text, cleans it, and summarizes
it with the pretrained `{MODEL_NAME}` model, presenting the original and the
summary side by side.

**Modules:** web scraping (`scraper.py`) · text preprocessing
(`text_processor.py`) · NLP summarization (`summarizer.py`) · UI (`app.py`) ·
exports (`exporter.py`) · configuration (`config.py`).
"""
    )
    st.markdown("### Limitations")
    st.markdown(
        """
- Scraping depends on the website's HTML structure and access policies.
- Model inference is slower on CPU; the first run also downloads the model.
- Abstractive summaries can omit details or occasionally misstate facts.
- Chunking long articles can slightly affect coherence.
- This is a summarization tool, **not** a fact-checking system.
"""
    )
    with st.expander("Troubleshooting quick reference"):
        st.markdown(
            """
- **Port already in use:** `python -m streamlit run app.py --server.port 8502`
- **Model download fails:** check internet, then delete the Hugging Face
  cache folder (`%USERPROFILE%\\.cache\\huggingface`) and retry.
- **Out of RAM:** close other programs; 8 GB RAM recommended for BART-large.
- **No article text:** the site layout may have changed, or the page is not
  a standard article — try Refresh or another link.
"""
        )
    st.caption("Full setup guide (Windows + Arabic notes): see README.md.")


# ===========================================================================
# Router
# ===========================================================================

# Apply navigation requests from buttons: st.session_state.nav is bound to a
# radio widget, so it may only be written BEFORE that widget is instantiated
# in the current run (Streamlit restriction).
_pending_nav = st.session_state.pop("nav_request", None)
if _pending_nav in NAV_OPTIONS:
    st.session_state.nav = _pending_nav

maybe_preload_model()

render_sidebar()

pages = {
    "Home": page_home,
    "Latest Articles": page_latest,
    "Custom URL": page_custom_url,
    "Settings / About": page_settings,
}
pages.get(st.session_state.nav, page_home)()
