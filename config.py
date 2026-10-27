"""
config.py — Central configuration and design tokens.

Every "magic number" and design constant used across the project lives here so
the rest of the code stays clean and easy to maintain.

العربية: هذا الملف يحتوي على كل الإعدادات الثابتة (الألوان، النموذج، إعدادات
اللخّص) حتى لا نكرر الأرقام والنصوص داخل باقي الملفات.
"""

# ---------------------------------------------------------------------------
# App identity
# ---------------------------------------------------------------------------
APP_NAME = "AI Article Summarizer"
APP_SUBTITLE = "Scrape · Summarize · Read"
TAGLINE = "Read Less. Understand More."
PAGE_ICON = "\U0001F4F0"  # newspaper
APP_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Rose & Burgundy palette (design tokens)
# ---------------------------------------------------------------------------
COLORS = {
    "background": "#FFF7F8",      # main page background
    "sidebar_bg": "#F3E0E7",      # sidebar background
    "burgundy": "#A63D62",        # primary
    "burgundy_dark": "#542338",   # dark primary
    "rose": "#D889A4",            # secondary rose
    "pale_rose": "#F9EAF0",       # subtle panels
    "card_bg": "#FFFFFF",         # cards
    "text": "#30212A",            # main text
    "text_muted": "#796572",      # secondary text
    "border": "#EBD7E0",          # borders
    "success": "#287A57",
    "warning": "#A86622",
    "error": "#B42342",
}

# Optional dark-mode overrides (same identities, darker surfaces).
DARK_COLORS = {
    "background": "#1B1117",
    "sidebar_bg": "#241620",
    "burgundy": "#C25A7F",
    "burgundy_dark": "#8A2F52",
    "rose": "#D889A4",
    "pale_rose": "#33202B",
    "card_bg": "#2A1A23",
    "text": "#F5E9EE",
    "text_muted": "#BCA2B0",
    "border": "#452B3A",
    "success": "#5FBF92",
    "warning": "#D89A50",
    "error": "#E15C7C",
}

FONT_STACK = 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif'

# ---------------------------------------------------------------------------
# Spacing / shape tokens
# ---------------------------------------------------------------------------
RADIUS_CARD = 16        # px — article cards
RADIUS_PANEL = 14       # px — summary panel / inputs
RADIUS_BUTTON = 10      # px — buttons
SPACE_SM = "8px"
SPACE_MD = "16px"
SPACE_LG = "28px"
SHADOW_CARD = "0 2px 10px rgba(84, 35, 56, 0.06)"
SHADOW_HOVER = "0 4px 16px rgba(84, 35, 56, 0.10)"
ARTICLE_FONT_PX = 16    # body text size for the reading panel

# ---------------------------------------------------------------------------
# Scraping configuration
# ---------------------------------------------------------------------------
SUPPORTED_DOMAINS = ("techcrunch.com", "www.techcrunch.com")
REQUEST_TIMEOUT = 15            # seconds
REQUEST_HEADERS = {
    # A normal browser-like User-Agent. Keep it polite: one request per page,
    # no retries loops, no anti-bot circumvention.
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}
MAX_CANDIDATES_TO_TRY = 8   # how many homepage links we try before giving up
MAX_ARTICLES = 3            # article cards shown in the library
MIN_ARTICLE_WORDS = 40      # minimum words for content to count as an article

# ---------------------------------------------------------------------------
# Summarization configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "facebook/bart-large-cnn"
MODEL_MAX_INPUT_TOKENS = 1024   # BART hard limit (tokens per forward pass)
TOKEN_SAFETY_MARGIN = 2         # room reserved for special tokens
MIN_SUMMARY_INPUT_WORDS = 15    # below this, summarizing is meaningless

# Summary length presets. min/max are TOKEN lengths passed to model.generate().
# They are safe bounds, not promises: abstractive models choose their own
# exact length inside these limits.
SUMMARY_PRESETS = {
    "Short": {
        "hint": "about 30–60 words",
        "min_length": 25,
        "max_length": 72,
    },
    "Medium": {
        "hint": "about 60–130 words",
        "min_length": 55,
        "max_length": 140,
    },
    "Long": {
        "hint": "about 130–220 words",
        "min_length": 120,
        "max_length": 230,
    },
}
DEFAULT_PRESET = "Medium"
SUMMARY_PRESET_ORDER = ["Short", "Medium", "Long"]

# --- Speed vs. quality knobs ---------------------------------------------
# num_beams=1 (greedy) is the fastest option and still deterministic.
# Raise to 2–4 in config.py for higher-quality (but slower) summaries.
NUM_BEAMS = 1
# How many article pages may be fetched concurrently for the library.
# Kept low (3) to stay polite to the website.
ARTICLE_FETCH_WORKERS = 3
# Multi-chunk output budget: each chunk aims for ~ (preset_max * FACTOR / n)
# tokens so N chunks don't over-generate relative to the final target.
CHUNK_OUT_BUDGET_FACTOR = 1.6
MIN_CHUNK_OUT_TOKENS = 60

# ---------------------------------------------------------------------------
# Reading / text configuration
# ---------------------------------------------------------------------------
READING_SPEED_WPM = 220     # average adult reading speed, words per minute

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = "DEBUG"   # switch to "INFO" for quieter logs
