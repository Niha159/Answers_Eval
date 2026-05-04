from __future__ import annotations

from difflib import SequenceMatcher

from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

_model = SentenceTransformer("all-MiniLM-L6-v2")


def get_cosine_similarity(text_a: str, text_b: str) -> float:
    embeddings = _model.encode([text_a, text_b])
    score = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return float(score)


def get_keyword_overlap_ratio(
    student_text: str, model_text: str, stopwords: set[str]
) -> float:
    student_tokens = [w for w in student_text.split() if w and w not in stopwords]
    model_tokens = [w for w in model_text.split() if w and w not in stopwords]
    if not model_tokens:
        return 0.0

    matched_count = 0
    # Use fuzzy matching to tolerate OCR misspellings
    for m_token in model_tokens:
        best_ratio = 0.0
        for s_token in student_tokens:
            ratio = SequenceMatcher(None, m_token, s_token).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
        # A ratio of >= 0.8 handles minor errors like 'algoritm' vs 'algorithm'
        if best_ratio >= 0.8:
            matched_count += 1

    return matched_count / len(model_tokens)


def get_char_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    matrix = vectorizer.fit_transform([text_a, text_b])
    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])


def get_hybrid_similarity(
    student_text: str, model_text: str, stopwords: set[str]
) -> dict[str, float]:
    semantic = get_cosine_similarity(student_text, model_text)
    keyword = get_keyword_overlap_ratio(student_text, model_text, stopwords)
    char_sim = get_char_similarity(student_text, model_text)

    # Blend semantic meaning with OCR-tolerant lexical signals.
    # Increased weights for character similarity and keyword (now fuzzy)
    # because they are much more robust to OCR degradation than strict sentence embeddings.
    hybrid = (0.50 * semantic) + (0.25 * keyword) + (0.25 * char_sim)
    hybrid = max(0.0, min(1.0, hybrid))

    return {
        "semantic": semantic,
        "keyword": keyword,
        "char": char_sim,
        "hybrid": hybrid,
    }
