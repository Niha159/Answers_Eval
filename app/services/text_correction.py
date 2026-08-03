from __future__ import annotations

import re


COMMON_OCR_CORRECTIONS = {
    "netwrok": "network", "netwroks": "networks",
    "protcol": "protocol", "protcols": "protocols",
    "algoritm": "algorithm", "algoritms": "algorithms",
    "computr": "computer", "computrs": "computers",
    "softwar": "software", "hardwar": "hardware",
    "databas": "database", "databas": "databases",
    "sysem": "system", "sysems": "systems",
    "functon": "function", "functons": "functions",
    "variabl": "variable", "variabls": "variables",
    "operatng": "operating", "processr": "processor",
    "memry": "memory", "archtecture": "architecture",
    "securty": "security", "threats": "threats",
    "peer-to-peer": "peer to peer", "p2p": "peer to peer",
}

try:
    from spellchecker import SpellChecker
    _spell = SpellChecker()
except ImportError:
    _spell = None


def correct_english_text(text: str) -> str:
    if not text.strip():
        return ""

    merged = re.sub(r"\s+", " ", text).strip()
    words = merged.split()
    corrected_words = []
    
    for word in words:
        clean_w = word.strip(".,;:!?()[]{}").lower()
        if clean_w in COMMON_OCR_CORRECTIONS:
            corrected_word = COMMON_OCR_CORRECTIONS[clean_w]
            # preserve original casing if title
            if word[0].isupper():
                corrected_word = corrected_word.capitalize()
            # re-attach punctuation
            prefix = word[:len(word) - len(word.lstrip(".,;:!?()[]{}"))]
            suffix = word[len(word.rstrip(".,;:!?()[]{}")):]
            corrected_words.append(f"{prefix}{corrected_word}{suffix}")
        else:
            corrected_words.append(word)

    result = " ".join(corrected_words)
    return _capitalize_sentences(result)


def _capitalize_sentences(text: str) -> str:
    if not text:
        return text
    parts = re.split(r"([.!?]\s+)", text)
    for i in range(0, len(parts), 2):
        if parts[i]:
            parts[i] = parts[i][0].upper() + parts[i][1:]
    return "".join(parts)
