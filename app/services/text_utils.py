import re

STOPWORDS = {
    "the",
    "is",
    "a",
    "an",
    "of",
    "to",
    "and",
    "in",
    "on",
    "for",
    "with",
    "as",
    "by",
    "at",
    "from",
}


def clean_text(text: str, remove_stopwords: bool = False) -> str:
    text = text.lower()
    # Keep unicode letters/digits so non-English OCR text is not dropped.
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip()
    if remove_stopwords:
        text = " ".join(word for word in text.split() if word not in STOPWORDS)
    return text
