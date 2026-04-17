"""
pdf_utils.py
------------
Extracts plain text from an uploaded PDF for style analysis.

Strategy (in order):
  1. pypdf  — fast, works for most text-based PDFs
  2. pdfplumber — better layout handling, catches cases pypdf misses
  3. Raises a clear error if both fail or the result is empty

The output is a single string of concatenated page text, ready to
pass directly into style_graph as `raw_notes`.
"""

from __future__ import annotations

import io
import logging

logger = logging.getLogger(__name__)

# ── Minimum viable text threshold ────────────────────────────────────────────
# If we extract fewer than this many characters the PDF is likely scanned /
# image-only. We raise early rather than sending garbage to the LLM.
MIN_CHARS = 200


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract all text from a PDF given its raw bytes.

    Args:
        file_bytes: raw bytes from st.file_uploader (uploaded_file.read())

    Returns:
        Extracted text as a single string.

    Raises:
        ValueError: if the PDF appears to be scanned / image-only
        RuntimeError: if all extraction methods fail
    """
    text = _try_pypdf(file_bytes)

    if not _is_sufficient(text):
        logger.info("pypdf extraction insufficient, falling back to pdfplumber")
        text = _try_pdfplumber(file_bytes)

    if not _is_sufficient(text):
        raise ValueError(
            "Could not extract enough text from this PDF. "
            "It may be a scanned document or image-based PDF. "
            "Please paste your text directly into the text area instead."
        )

    logger.info("PDF extraction successful: %d characters", len(text))
    return text.strip()


def _try_pypdf(file_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        pages = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            pages.append(page_text)

        return "\n\n".join(pages)

    except Exception as e:
        logger.warning("pypdf extraction failed: %s", e)
        return ""


def _try_pdfplumber(file_bytes: bytes) -> str:
    try:
        import pdfplumber

        pages = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                pages.append(page_text)

        return "\n\n".join(pages)

    except Exception as e:
        logger.warning("pdfplumber extraction failed: %s", e)
        return ""


def _is_sufficient(text: str) -> bool:
    return bool(text) and len(text.strip()) >= MIN_CHARS