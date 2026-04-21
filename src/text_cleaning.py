"""Text normalization functions for resumes and job descriptions."""

from __future__ import annotations

import re


def normalize_whitespace(text: str) -> str:
    """Collapse excessive whitespace while keeping readable line breaks."""

    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_text(text: str) -> str:
    """Clean noisy extracted document text."""

    if not text:
        return ""
    text = text.replace("\r", "\n")
    text = re.sub(r"[\u2022\u25cf\u25aa]", "-", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    return normalize_whitespace(text)


def simple_tokens(text: str) -> list[str]:
    """Return lowercase alphanumeric tokens useful for lightweight matching."""

    return re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]*", text.lower())

