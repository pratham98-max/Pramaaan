"""Unicode normalization and lightweight script-based language detection."""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

SupportedLang = Literal["en", "mr", "hi", "ta", "bn"]

# Python's \w drops Indic vowel signs and splits words, so include those blocks
# (all of Devanagari except the danda punctuation U+0964/U+0965).
WORD_RE = re.compile(r"[\w\u0900-\u0963\u0966-\u097F\u0980-\u09FF\u0B80-\u0BFF\u200c\u200d]+")

# ponytail: script heuristic; use a real language-ID model (fastText) if it misfires.
_MARATHI_MARKERS = (
    "ळ",
    "च्या",
    "आहे",
    "नाही",
    "आणि",
    "झाले",
    "होणार",
    "मध्ये",
    "येथे",
    "सांगितले",
    "पुणे",
    "मुंबई",
    "मराठी",
)


def is_marathi(text: str) -> bool:
    """Return True when Devanagari text carries Marathi-specific letters or words."""
    return any(marker in text for marker in _MARATHI_MARKERS)


def normalize_text(text: str) -> str:
    """Normalize input text to Unicode NFC and trim outer whitespace."""
    return unicodedata.normalize("NFC", text).strip()


def detect_language(text: str) -> SupportedLang:
    """Detect the language among en, mr, hi, ta, bn from its script (see is_marathi)."""
    devanagari_count = 0
    tamil_count = 0
    bengali_count = 0

    for ch in text:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F:
            devanagari_count += 1
        elif 0x0B80 <= code <= 0x0BFF:
            tamil_count += 1
        elif 0x0980 <= code <= 0x09FF:
            bengali_count += 1

    if tamil_count > 0:
        return "ta"
    if bengali_count > 0:
        return "bn"
    if devanagari_count > 0:
        return "mr" if is_marathi(text) else "hi"
    return "en"
