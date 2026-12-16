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
    latin_count = 0

    # A link is Latin whatever the post's language, so it does not count.
    for ch in re.sub(r"(?:https?://|www\.)\S+", " ", text):
        code = ord(ch)
        if 0x0900 <= code <= 0x097F:
            devanagari_count += 1
        elif 0x0B80 <= code <= 0x0BFF:
            tamil_count += 1
        elif 0x0980 <= code <= 0x09FF:
            bengali_count += 1
        elif ch.isascii() and ch.isalpha():
            latin_count += 1

    # The script with the most letters wins, so a stray character does not decide it.
    indic = max(tamil_count, bengali_count, devanagari_count)
    if indic == 0 or latin_count > indic:
        return "en"
    if tamil_count == indic:
        return "ta"
    if bengali_count == indic:
        return "bn"
    return "mr" if is_marathi(text) else "hi"
