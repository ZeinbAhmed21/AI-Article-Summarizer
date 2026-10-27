"""
exporter.py — TXT and DOCX export generation.

Everything is generated in memory (str / bytes), ready to be handed straight
to st.download_button. Microsoft Word is NOT required to create the .docx
file — python-docx writes the OOXML format itself.

العربية: هذه الوحدة تحفّص الملخّص في ملفين: نصي (TXT) وملف وورد (DOCX).
لا حاجة لتثبيت برنامج Word لأي شيء — الملف يُنشأ برمجياً.
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import List, Optional

from config import APP_NAME, MODEL_NAME

try:
    from docx import Document
    from docx.shared import Pt, RGBColor
    _DOCX_AVAILABLE = True
    _DOCX_IMPORT_ERROR: Optional[Exception] = None
except Exception as exc:          # pragma: no cover - depends on environment
    Document = None               # type: ignore[assignment]
    _DOCX_AVAILABLE = False
    _DOCX_IMPORT_ERROR = exc


class ExportError(Exception):
    """Raised when an export file could not be produced."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _generated_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _stat_lines(original_words: int, summary_words: int, num_chunks: int,
                model_name: str) -> List[str]:
    ratio = (summary_words / original_words) if original_words > 0 else 0.0
    return [
        f"Original words: {original_words}",
        f"Summary words: {summary_words}",
        f"Compression ratio: {ratio:.0%} (summary size vs. original)",
        f"Chunks processed: {num_chunks}",
        f"Model: {model_name}",
        f"Generated: {_generated_stamp()} by {APP_NAME}",
    ]


# ---------------------------------------------------------------------------
# TXT
# ---------------------------------------------------------------------------

def build_txt(
    title: str,
    url: str,
    summary: str,
    author: Optional[str] = None,
    published: Optional[str] = None,
    original_words: int = 0,
    summary_words: int = 0,
    num_chunks: int = 1,
    model_name: str = MODEL_NAME,
) -> str:
    """Build a readable UTF-8 text export."""
    lines = [
        title or "Untitled article",
        "=" * min(60, max(10, len(title or ""))),
        f"Source URL: {url}",
        f"Author: {author or 'Not available'}",
        f"Published: {published or 'Not available'}",
        "",
        "AI SUMMARY",
        "-" * 10,
        summary,
        "",
        "SUMMARY STATISTICS",
        "-" * 18,
    ]
    lines.extend(_stat_lines(original_words, summary_words, num_chunks,
                             model_name))
    lines.append("")
    lines.append(
        "NOTE: This is an AI-generated abstractive summary. It may omit "
        "details or misstate facts — verify important information at the "
        "source URL above."
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------

_BURGUNDY_RGB = RGBColor(0xA6, 0x3D, 0x62) if _DOCX_AVAILABLE else None
_DARK_RGB = RGBColor(0x30, 0x21, 0x2A) if _DOCX_AVAILABLE else None
_MUTED_RGB = RGBColor(0x79, 0x65, 0x72) if _DOCX_AVAILABLE else None


def build_docx(
    title: str,
    url: str,
    summary: str,
    author: Optional[str] = None,
    published: Optional[str] = None,
    original_words: int = 0,
    summary_words: int = 0,
    num_chunks: int = 1,
    model_name: str = MODEL_NAME,
) -> bytes:
    """Build a formatted Word document (.docx) as raw bytes."""
    if not _DOCX_AVAILABLE:
        raise ExportError(
            "DOCX export needs the 'python-docx' package. "
            "Install it with: pip install python-docx "
            f"(import error: {_DOCX_IMPORT_ERROR})"
        )
    try:
        document = Document()

        # Title
        heading = document.add_heading(title or "Untitled article", level=1)
        for run in heading.runs:
            run.font.color.rgb = _BURGUNDY_RGB

        # Metadata block
        for label, value in (
            ("Author", author),
            ("Published", published),
            ("Source", url),
        ):
            para = document.add_paragraph()
            label_run = para.add_run(f"{label}: ")
            label_run.bold = True
            label_run.font.size = Pt(10)
            label_run.font.color.rgb = _MUTED_RGB
            value_run = para.add_run(value or "Not available")
            value_run.font.size = Pt(10)
            value_run.font.color.rgb = _DARK_RGB

        document.add_paragraph()

        # Summary section
        summary_heading = document.add_heading("AI Summary", level=2)
        for run in summary_heading.runs:
            run.font.color.rgb = _BURGUNDY_RGB
        for chunk_para in (summary or "").split("\n\n"):
            if chunk_para.strip():
                para = document.add_paragraph(chunk_para.strip())
                for run in para.runs:
                    run.font.size = Pt(12)

        document.add_paragraph()

        # Statistics
        stats_heading = document.add_heading("Summary Statistics", level=3)
        for run in stats_heading.runs:
            run.font.color.rgb = _DARK_RGB
        for line in _stat_lines(original_words, summary_words, num_chunks,
                                model_name):
            para = document.add_paragraph(line, style="List Bullet")
            for run in para.runs:
                run.font.size = Pt(10)
                run.font.color.rgb = _MUTED_RGB

        note = document.add_paragraph()
        note_run = note.add_run(
            "AI-generated abstractive summary — verify important information "
            "at the source URL above."
        )
        note_run.italic = True
        note_run.font.size = Pt(9)
        note_run.font.color.rgb = _MUTED_RGB

        buffer = io.BytesIO()
        document.save(buffer)
        return buffer.getvalue()
    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"Could not create the DOCX file: {exc}") from exc


# ---------------------------------------------------------------------------
# Safe filename helper
# ---------------------------------------------------------------------------

def safe_filename(title: str, extension: str, prefix: str = "summary") -> str:
    """Turn an article title into a filesystem-friendly file name."""
    base = (title or "article").lower()
    base = "".join(ch if ch.isalnum() else "-" for ch in base)
    while "--" in base:
        base = base.replace("--", "-")
    base = base.strip("-")[:60].strip("-") or "article"
    return f"{prefix}-{base}.{extension.lstrip('.')}"
