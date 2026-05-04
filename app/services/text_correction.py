from __future__ import annotations

import re


def correct_english_text(text: str) -> str:
    if not text.strip():
        return ""

    merged = re.sub(r"\s+", " ", text).strip()
    return _capitalize_sentences(merged)


def _capitalize_sentences(text: str) -> str:
    if not text:
        return text
    parts = re.split(r"([.!?]\s+)", text)
    for i in range(0, len(parts), 2):
        if parts[i]:
            parts[i] = parts[i][0].upper() + parts[i][1:]
    return "".join(parts)
