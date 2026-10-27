"""
summarizer.py — BART abstractive summarization with token-aware chunking.

Design:
- Lazy loading: the model is downloaded/initialized only the first time a
  summary is requested (it can be ~1.6 GB).
- Singleton: at most one copy of the model lives in memory per process.
- Chunking: long articles are split on token boundaries (never a blind
  character cut), each chunk is summarized, partial summaries are combined,
  and a second pass is run when the combined text still exceeds the model's
  input limit.
- Deterministic: do_sample=False, so repeated runs give stable output.

Limitations (be honest with users): abstractive models may omit details or
occasionally state things inaccurately. Always keep the source link visible.

العربية: هذه الوحدة تلخّص المقال باستخدام نموذج BART من Hugging Face.
المقال الطويل يُقسّم أولاً إلى أجزاء يدخل كل منها في حد النموذج، ثم نلخّص كل
جزء، ثم نجمع النتائج ونلخّصها مرة ثانية عند الحاجة.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from config import (
    CHUNK_OUT_BUDGET_FACTOR,
    DEFAULT_PRESET,
    MIN_CHUNK_OUT_TOKENS,
    MIN_SUMMARY_INPUT_WORDS,
    MODEL_MAX_INPUT_TOKENS,
    MODEL_NAME,
    NUM_BEAMS,
    SUMMARY_PRESETS,
    TOKEN_SAFETY_MARGIN,
)
from text_processor import (
    clean_article_text,
    compression_ratio,
    count_words,
    split_into_token_chunks,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class SummarizationError(Exception):
    """Base class for summarization problems."""


class ModelLoadError(SummarizationError):
    """Model could not be downloaded or initialized."""


class InferenceError(SummarizationError):
    """The model ran but failed to produce a summary."""


class InputTooShortError(SummarizationError):
    """Text is too short to summarize meaningfully."""


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SummaryResult:
    summary: str
    original_words: int
    summary_words: int
    num_chunks: int
    passes: int
    model_name: str
    device: str
    elapsed_seconds: float
    preset: str = DEFAULT_PRESET

    @property
    def ratio(self) -> float:
        """Summary size relative to the original article (lower = shorter)."""
        return compression_ratio(self.original_words, self.summary_words)

    @property
    def ratio_label(self) -> str:
        return f"{self.ratio:.0%}"


# ---------------------------------------------------------------------------
# Summarizer
# ---------------------------------------------------------------------------

# bart-large-cnn sometimes prefixes its output with "CNN —".
_CNN_PREFIX_RE = re.compile(r"^CNN\s*[—–-]\s*", re.IGNORECASE)

# How many chunks are summarized in ONE forward pass (CPU-friendly batch).
_GENERATE_BATCH_SIZE = 4


def chunk_output_budget(num_chunks: int, preset_max: int) -> int:
    """Per-chunk output token budget for a multi-chunk article.

    With N chunks we do NOT want N full-size summaries (that over-generates
    relative to the user's chosen length and wastes CPU time). Budget per
    chunk = preset_max * FACTOR / N, floored so short chunks still produce
    meaningful text.

    Example (Medium, max 140): 1 chunk -> 140, 2 chunks -> 112, 3 -> 74.
    """
    if num_chunks <= 1:
        return preset_max
    scaled = int(preset_max * CHUNK_OUT_BUDGET_FACTOR / num_chunks)
    return min(preset_max, max(MIN_CHUNK_OUT_TOKENS, scaled))


class Summarizer:
    """Wraps facebook/bart-large-cnn with safe, chunked inference."""

    def __init__(self, model_name: str = MODEL_NAME,
                 device: Optional[str] = None) -> None:
        self.model_name = model_name
        self._requested_device = device
        self._model = None
        self._tokenizer = None
        self._device = None
        self._load_lock = threading.Lock()

    # -- loading ------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _resolve_device(self) -> str:
        if self._requested_device:
            return self._requested_device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:      # torch missing/broken -> CPU attempt anyway
            return "cpu"

    def load(self) -> None:
        """Download (first time only) and initialize the model."""
        if self.is_loaded:
            return
        with self._load_lock:
            if self.is_loaded:
                return
            try:
                import torch
                from transformers import (
                    AutoModelForSeq2SeqLM,
                    AutoTokenizer,
                )
            except ImportError as exc:
                raise ModelLoadError(
                    "The 'torch' and 'transformers' packages are required. "
                    "Install dependencies with: pip install -r requirements.txt"
                ) from exc

            self._device = self._resolve_device()
            try:
                logger.info("Loading %s on %s…", self.model_name, self._device)
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name
                )
                self._model.to(self._device)
                self._model.eval()
            except Exception as exc:   # download issues, out of RAM, disk...
                self._model = None
                self._tokenizer = None
                logger.exception("Model loading failed")
                raise ModelLoadError(
                    f"Could not load the model '{self.model_name}'. Common "
                    "causes: no internet on first run, not enough free RAM "
                    "(8 GB recommended) or disk space, or a corrupted "
                    f"download cache. Original error: {exc}"
                ) from exc
            logger.info("Model ready on %s", self._device)

    # -- inference ----------------------------------------------------------

    def _generate_many(self, texts: List[str], min_length: int,
                       max_length: int) -> List[str]:
        """Summarize several model-sized texts in batched forward passes.

        Batching is a major CPU speedup: N chunks are encoded/padded once
        and generated together instead of running N separate sessions.
        """
        import torch

        results: List[str] = []
        try:
            for start in range(0, len(texts), _GENERATE_BATCH_SIZE):
                group = texts[start:start + _GENERATE_BATCH_SIZE]
                inputs = self._tokenizer(
                    group,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=MODEL_MAX_INPUT_TOKENS,
                ).to(self._device)
                gen_kwargs = dict(
                    max_length=max_length,
                    min_length=max(0, min(min_length, max_length - 5)),
                    do_sample=False,       # deterministic
                    num_beams=NUM_BEAMS,   # 1 = greedy = fastest
                    no_repeat_ngram_size=3,
                    early_stopping=NUM_BEAMS > 1,
                )
                if NUM_BEAMS == 1:
                    # The model ships generation_config.json with
                    # length_penalty=2.0 (a beam-only flag). Neutralize it
                    # so transformers does not warn on every call; greedy
                    # decoding ignores it anyway.
                    gen_kwargs["length_penalty"] = 1.0
                with torch.inference_mode():
                    output_ids = self._model.generate(
                        **inputs, **gen_kwargs
                    )
                for row in output_ids:
                    text_out = self._tokenizer.decode(
                        row, skip_special_tokens=True
                    ).strip()
                    results.append(_CNN_PREFIX_RE.sub("", text_out).strip())
            return results
        except Exception as exc:
            logger.exception("Inference failed")
            # Friendly special case: insufficient memory during generation.
            msg = str(exc).lower()
            if "out of memory" in msg or "not enough memory" in msg:
                raise InferenceError(
                    "The model ran out of memory while generating. Close "
                    "other applications to free RAM, restart the app, and "
                    "try a shorter summary length or a shorter article."
                ) from exc
            raise InferenceError(
                f"The model failed while generating a summary: {exc}"
            ) from exc

    def summarize(
        self,
        text: str,
        preset: str = DEFAULT_PRESET,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> SummaryResult:
        """Summarize cleaned article text. Raises SummarizationError variants.

        `preset` is one of config.SUMMARY_PRESETS ("Short"/"Medium"/"Long").
        `progress_callback` receives human-readable progress messages.
        """
        text = clean_article_text(text or "")
        original_words = count_words(text)
        if original_words == 0:
            raise InputTooShortError("There is no text to summarize.")
        if original_words < MIN_SUMMARY_INPUT_WORDS:
            raise InputTooShortError(
                f"The article has only {original_words} words — too short to "
                "summarize meaningfully."
            )
        if preset not in SUMMARY_PRESETS:
            raise ValueError(
                f"Unknown summary preset {preset!r}. "
                f"Choose one of: {', '.join(SUMMARY_PRESETS)}."
            )

        notify = progress_callback or (lambda _msg: None)
        started = time.time()
        self.load()
        assert self._tokenizer is not None and self._device is not None

        cfg = SUMMARY_PRESETS[preset]
        limit = MODEL_MAX_INPUT_TOKENS - TOKEN_SAFETY_MARGIN

        # Chunk using the real tokenizer: boundaries follow token limits,
        # not arbitrary character counts.
        notify("Splitting the article into model-sized chunks…")
        chunks = split_into_token_chunks(
            text, self._tokenizer.encode, max_tokens=limit
        )
        num_chunks = len(chunks)

        # Output budget: one full-size budget for a single chunk; for N
        # chunks each takes a slice of the target so the batch does not
        # over-generate (faster and closer to the requested length).
        max_length = chunk_output_budget(num_chunks, cfg["max_length"])
        if num_chunks == 1:
            chunk_tokens = len(self._tokenizer.encode(text))
            max_length = min(max_length, max(24, chunk_tokens - 2))
        min_length = max(0, min(cfg["min_length"], max_length - 5))

        # Pass 1: batched summarization of every chunk.
        partials: List[str] = []
        for start in range(0, len(chunks), _GENERATE_BATCH_SIZE):
            group = chunks[start:start + _GENERATE_BATCH_SIZE]
            if num_chunks > 1:
                notify(
                    f"Summarizing chunks {start + 1}–"
                    f"{start + len(group)} of {num_chunks}…"
                )
            else:
                notify("Generating the summary…")
            partials.extend(self._generate_many(group, min_length, max_length))

        combined = clean_article_text(
            " ".join(p for p in partials if p)
        )
        passes = 1

        # Pass 2 (only for long articles): the combined partial summaries may
        # still exceed the model input, or the user asked for a shorter text.
        if num_chunks > 1 and combined:
            combined_tokens = len(self._tokenizer.encode(combined))
            if combined_tokens > limit:
                notify("Re-summarizing the combined result…")
                second_chunks = [
                    c for c in split_into_token_chunks(
                        combined, self._tokenizer.encode, max_tokens=limit
                    ) if c.strip()
                ]
                second_max = chunk_output_budget(
                    len(second_chunks), cfg["max_length"]
                )
                second_min = max(0, min(cfg["min_length"], second_max - 5))
                second_partials = self._generate_many(
                    second_chunks, second_min, second_max
                )
                combined = clean_article_text(
                    " ".join(p for p in second_partials if p)
                )
                passes = 2

        if not combined:
            raise InferenceError("The model produced an empty summary.")

        elapsed = round(time.time() - started, 1)
        logger.info(
            "Summarized %s words into %s words (%s chunk(s), %s pass(es))",
            original_words, count_words(combined), num_chunks, passes,
        )
        return SummaryResult(
            summary=combined,
            original_words=original_words,
            summary_words=count_words(combined),
            num_chunks=num_chunks,
            passes=passes,
            model_name=self.model_name,
            device=self._device or "cpu",
            elapsed_seconds=elapsed,
            preset=preset,
        )


# ---------------------------------------------------------------------------
# Module-level singleton (one model copy per process)
# ---------------------------------------------------------------------------

_SINGLETON: Optional[Summarizer] = None
_SINGLETON_LOCK = threading.Lock()


def get_summarizer(model_name: str = MODEL_NAME) -> Summarizer:
    """Return the shared Summarizer, creating it on first use."""
    global _SINGLETON
    with _SINGLETON_LOCK:
        if _SINGLETON is None or _SINGLETON.model_name != model_name:
            _SINGLETON = Summarizer(model_name=model_name)
        return _SINGLETON
