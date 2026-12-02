# 🌹 AI Article Summarizer

<p><img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&labelColor=2b2b2b&logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&labelColor=2b2b2b&logo=streamlit&logoColor=white" alt="Streamlit">
<img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&labelColor=2b2b2b&logo=huggingface&logoColor=black" alt="Hugging Face">
<img src="https://img.shields.io/badge/NLP-6f42c1?style=flat-square&labelColor=2b2b2b" alt="NLP"></p>

**Tagline:** *Read Less. Understand More.*

An interactive **Streamlit** app that fetches TechCrunch articles, extracts and
cleans their text, summarizes them with the **facebook/bart-large-cnn**
abstractive NLP model from Hugging Face, and shows the original article next to
the AI summary in a Rose & Burgundy editorial interface — with TXT and DOCX
export.

> **عربي باختصار:** هذا تطبيق ويب يجلب مقالات من موقع TechCrunch، ينظّف نصها،
> ثم يلخّصها باستخدام نموذج ذكاء اصطناعي اسمه BART، ويعرض الملخّص بجانب المقال
> الأصلي مع إمكانية تنزيل الملخّص كملف نصي أو ملف Word. هذا الدليل يشرح
> التثبيت خطوة بخطوة بالإنجليزية مع شرح عربي للخطوات الصعبة.

---

## Table of contents

1. [What the app does](#1-what-the-app-does)
2. [Project structure](#2-project-structure)
3. [Architecture in one picture](#3-architecture-in-one-picture)
4. [Windows installation guide](#4-windows-installation-guide)
5. [How to use the app](#5-how-to-use-the-app)
6. [Troubleshooting](#6-troubleshooting)
7. [Tests](#7-tests)
8. [Academic / project presentation](#8-academic--project-presentation)
9. [Responsible use](#9-responsible-use)

---

## 1. What the app does

- 📰 Fetches up to **three** TechCrunch article candidates from the homepage
  (first valid links in page order — *not* claimed to be the newest three).
- 🔗 Accepts **any supported TechCrunch article URL** in the Custom URL tab.
- 🧹 Extracts title, author, publication date, image, and body text with
  fallback selectors (the site's layout can change).
- 🤖 Summarizes with `facebook/bart-large-cnn` (deterministic inference,
  CPU-friendly, cached after first load).
- 📚 **Token-aware chunking** for long articles: chunk → summarize each →
  combine → second pass when the combined text still exceeds the model limit.
- 📊 Shows summary words, original words, compression ratio, chunk count.
- ⬇️ Exports summaries as **TXT** and **DOCX** (no Microsoft Word needed).
- 🌙 Optional dark mode.
- ⚠️ Every summary keeps a link to the source so you can verify facts —
  abstractive models can omit or occasionally misstate details.

## 2. Project structure

```
AI-Article-Summarizer/
│
├── app.py               # Streamlit UI, navigation, session state, CSS theme
├── scraper.py           # HTTP fetching + TechCrunch extraction (requests + BS4)
├── summarizer.py        # BART loading, token-aware chunking, inference
├── text_processor.py    # Cleaning, word counting, reading time, chunking
├── exporter.py          # TXT and DOCX generation (in memory)
├── download_model.py    # Terminal helper: download/repair the BART model
├── run_app.bat          # One-click Windows CMD launcher (venv + deps + run)
├── config.py            # Palette, model settings, timeouts, presets
├── requirements.txt     # Dependencies
├── README.md            # This file
├── .gitignore
├── .streamlit/
│   └── config.toml      # Rose & Burgundy Streamlit theme defaults
├── assets/
│   └── README.md        # Optional local assets
└── tests/
    ├── test_text_processor.py        # cleaning, counting, chunking
    ├── test_scraper_helpers.py       # URLs, extraction, mocked HTTP errors
    ├── test_summarizer_validation.py # fast-fail guards + result stats (no model)
    ├── test_speed_features.py        # output budgets + parallel fetching
    └── test_exporter.py              # TXT and DOCX output
```

**Why modular?** Each file has one job. You can test `text_processor.py`
without internet, swap the model inside `summarizer.py` without touching the
UI, and restyle `app.py` without touching scraping logic.

## 3. Architecture in one picture

```
TechCrunch homepage / your URL
        │  requests (timeout, polite headers, status handling)
        ▼
   scraper.py ──► BeautifulSoup ──► title / author / date / paragraphs
        │
        ▼
 text_processor.py ──► clean text, count words, split into ≤1024-token chunks
        │
        ▼
 summarizer.py ──► BART: chunk → summarize → combine → (2nd pass if needed)
        │
        ▼
     app.py (Streamlit, Rose & Burgundy) ──► reader + summary panels
        │
        ▼
  exporter.py ──► TXT / DOCX downloads
```

## 4. Windows installation guide

### Step 1: Install Python (3.11 recommended)

Download the **64-bit** installer from <https://www.python.org/downloads/>.
During setup, **tick "Add Python to PATH"** at the bottom of the first screen,
then click *Install Now*.

> **عربي:** حمّل بايثون نسخة 3.11 من الموقع الرسمي. عند التثبيت، مهم جداً
> أن تضع علامة ✅ أمام خيار **"Add Python to PATH"** قبل الضغط على Install.

Verify by opening **Command Prompt** (`Win + R` → type `cmd` → Enter):

```
python --version
```

You should see `Python 3.11.x`. (3.10–3.12 also work.)

### Step 2: Open the project

Extract the ZIP, then open the `AI-Article-Summarizer` folder in
**Visual Studio Code** (`File → Open Folder…`).

> **عربي:** فك ضغط ملف ZIP، ثم افتح المجلد في برنامج VS Code.

### Step 3: Open a terminal

In VS Code: **Terminal → New Terminal** (`Ctrl + ~`). A Command Prompt or
PowerShell window in the project folder also works.

### Step 4: Create a virtual environment

```
py -3.11 -m venv .venv
```

> **عربي:** هذه الأمر ينشئ "بيئة معزولة" خاصة بالمشروع حتى لا تتعارض
> مكتبات هذا المشروع مع مشاريعك الأخرى. استبدل `3.11` برقم بايثون المثبت
> عندك إن اختلف.

### Step 5: Activate the environment

**Command Prompt:**

```
.venv\Scripts\activate
```

**PowerShell:**

```
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the script with *"running scripts is disabled"*:

```
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

then run the activation command again.

> **عربي:** بعد تفعيل البيئة سترى `( .venv )` في بداية سطر الأوامر. إذا
> رفض باورشيل التفعيل، نفّذ أمر SetExecutionPolicy أولاً كما هو موضح.

### Step 6: Install dependencies

```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **عربي:** هذا يستغرق وقتاً، خصوصاً لأن مكتبة PyTorch كبيرة (حوالي 2 جيجا).
> انتظر حتى ينتهي.

**If PyTorch fails to install**, install the CPU wheel explicitly first:

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Other fixes: update pip (shown above), check you have ~5 GB free disk space,
and prefer the 64-bit Python installer.

### Step 7: Run the app

**Option A — easiest:** double-click **`run_app.bat`**. It creates the
virtual environment on first run, installs anything missing, and starts the
app (you can use this every time).

**Option B — manual (CMD):**

```
python -m streamlit run app.py
```

Streamlit prints a local URL, usually <http://localhost:8501>, and opens it in
your browser automatically. Stop the server with `Ctrl + C` in the terminal.

> **عربي:** بعد تشغيل الأمر سيفتح المتصفح تلقائياً. لإيقاف التطبيق اضغط
> `Ctrl + C` داخل الطرفية (النافذة السوداء).

### Step 8: First summarization

- The **first** time you press *Generate Summary*, the app downloads the BART
  model (~1.6 GB) — internet required. It is cached afterwards.
- The app also **warms the model up in the background** while you browse, so
  by the time you pick an article the model is usually already loaded.
- Measured on the delivery machine (Intel i5-1135G7, CPU-only, 810-word
  article, 2 chunks): **~34 s cold** (includes loading the model) and
  **~10 s warm** (every later summary). Hardware and article length vary.
- **If the download is interrupted** (closed window, dropped connection), run:

  ```
  python download_model.py
  ```

  It resumes from where it stopped. Use `python download_model.py --check`
  to see whether the model is already complete.

**Tuning speed vs. quality.** Summaries use greedy decoding
(`NUM_BEAMS = 1` in `config.py`) — the fastest option, still deterministic.
Set `NUM_BEAMS` to `2`–`4` for higher-quality (but slower) beam-search
summaries. Multi-chunk articles are summarized in **batches** (several chunks
per forward pass) with a shared output budget, and article pages are fetched
with a small polite worker pool (max 3 concurrent requests).

> **عربي:** أول ضغطة على *Generate Summary* بتستغرق وقت أطول (تحميل النموذج
> + التوليد)، وبعدها التلخيص بيصير أسرع بكتير. السرعة الافتراضية مضبوطة
> على `NUM_BEAMS = 1` في ملف `config.py` — لو عايز جودة أعلى بدلاً من
> السرعة، غيّر الرقم لـ `2` أو `4`.

### Step 9: Quick self-test (optional)

```
pip install pytest
pytest tests -q
```

All offline tests should pass. To also run the live scraping test:

```
set RUN_LIVE_TESTS=1
pytest tests/test_scraper_helpers.py -q
```

## 5. How to use the app

| Tab | What to do |
|-----|------------|
| **Home** | Overview and quick navigation. |
| **Latest Articles** | Cards with real scraped data. Click *Read & Summarize*. Refresh button re-fetches. Search box filters titles. |
| **Custom URL** | Paste a TechCrunch article link (e.g. `https://techcrunch.com/2026/10/26/some-slug/`) and press *Load Article*. |
| **Settings / About** | Limitations, module map, troubleshooting quick reference. |

The **sidebar** controls summary length (Short / Medium / Long — approximate
word ranges, not promises), export formats (TXT/DOCX), and navigation.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `'python' is not recognized` | Reinstall Python with **Add to PATH** ticked, or use `py -3.11` instead of `python`. |
| `pip` conflicts / weird package errors | Recreate the virtual environment (Steps 4–6). |
| PyTorch install fails | `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| SSL / network errors while scraping | Check your internet connection, corporate proxy, or firewall. The app uses standard HTTPS only. |
| Model download fails | First try `python download_model.py` — it downloads/resumes the model (~1.6 GB) from the terminal and repairs interrupted downloads. If `huggingface.co` file CDN is blocked on your network, use `python download_model.py --endpoint https://hf-mirror.com`. You can also delete the cache folder (`%USERPROFILE%\.cache\huggingface`) and retry. |
| Out of memory (RAM) | Close other apps; 8 GB RAM recommended for BART-large. Summarize shorter articles first. |
| "No article text could be extracted" | The page may not be a normal article, or TechCrunch changed its HTML layout (selectors in `scraper.py` may need updating). Try *Refresh* or another link. |
| Access denied (403/429) | The site is limiting automated requests. Wait and retry. The app never bypasses access controls. |
| `Port 8501 is already in use` | `python -m streamlit run app.py --server.port 8502` |
| Slow first summary | Normal: model download + CPU inference. Subsequent runs are faster. |

## 7. Tests

Run everything offline:

```
pytest tests -q
```

Covered: empty-text cleaning, whitespace normalization, HTML-leftover removal,
word counting, reading time, compression ratio, chunking boundaries (including
oversized single sentences), URL validation, unsupported domains, mocked HTTP
403/404/429/500/timeout/connection errors, link discovery + deduplication,
metadata/body extraction, missing-content failures, summarizer fast-fail
guards (empty/short input, bad presets) and result statistics, per-chunk
output budgeting, **parallel library loading** (ordering, failure skipping,
politeness cap), TXT output, and DOCX output. Network is **mocked** — the
offline suite never depends on TechCrunch, and no test downloads the model.

Result in the delivery environment: **62 passed, 2 skipped** (the skips are
the opt-in live test and the DOCX test when `python-docx` is missing).

An opt-in live test (`RUN_LIVE_TESTS=1`) fetches one real article.

**Not covered by automated tests:** BART inference itself (requires downloading
the ~1.6 GB model) and the visual UI. See the test report in the delivery
notes for what was verified in this environment.

## 8. Academic / project presentation

**Problem statement.** Reading lengthy technology news articles takes time.
Automatic abstractive summarization can help readers identify the main ideas
more quickly.

**Proposed solution.** Scrape article text, clean it, summarize it with a
pretrained BART model, and present original vs. summary in an interactive
interface with export options.

**Main modules.** Web scraping · text preprocessing · NLP summarization ·
user interface · export functionality · error handling.

**Limitations.**

- Scraping depends on the website's HTML structure and access policies.
- Model inference may be slow on CPU; the first run downloads the model.
- Summaries can omit or misrepresent details (abstractive generation).
- Chunking long articles may affect coherence.
- This is a summarization tool, **not** a fact-checking system.

**Possible future improvements.**

- Additional supported news sources.
- Side-by-side comparison of summarization models.
- ROUGE-based evaluation using reference summaries.
- Human evaluation of factual consistency and readability.
- Summary history and article search.
- Optional multilingual summarization with a suitable model.
- Improved caching and deployment (e.g. Streamlit Community Cloud).

## 9. Responsible use

The app performs ordinary page requests at human speed — one page load per
action, with a normal browser User-Agent. It does **not** bypass paywalls,
authentication, anti-bot systems, or robots restrictions. Website content
belongs to its publishers; use summaries for personal reading assistance and
open the source link to support the original reporting.
