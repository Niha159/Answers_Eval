from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


@lru_cache(maxsize=2048)
def _get_text_embedding(text: str):
    return _get_model().encode(text)


def get_cosine_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    emb_a = _get_text_embedding(text_a)
    emb_b = _get_text_embedding(text_b)
    score = cosine_similarity([emb_a], [emb_b])[0][0]
    return float(score)


def get_batch_cosine_similarities(pairs: list[tuple[str, str]]) -> list[float]:
    if not pairs:
        return []

    texts: list[str] = []
    pair_indices: list[tuple[int, int]] = []
    for student_text, model_text in pairs:
        if not student_text.strip() or not model_text.strip():
            continue
        start = len(texts)
        texts.extend([student_text, model_text])
        pair_indices.append((start, start + 1))

    scores = [0.0] * len(pairs)
    if not texts:
        return scores

    embeddings = _get_model().encode(texts, batch_size=32, show_progress_bar=False)
    pair_cursor = 0
    for idx, (student_text, model_text) in enumerate(pairs):
        if not student_text.strip() or not model_text.strip():
            continue
        emb_a_idx, emb_b_idx = pair_indices[pair_cursor]
        pair_cursor += 1
        score = cosine_similarity([embeddings[emb_a_idx]], [embeddings[emb_b_idx]])[0][0]
        scores[idx] = float(score)
    return scores


def get_keyword_overlap_ratio(
    student_text: str, model_text: str, stopwords: set[str]
) -> float:
    student_tokens = [w for w in student_text.split() if w and w not in stopwords]
    model_tokens = [w for w in model_text.split() if w and w not in stopwords]
    if not model_tokens:
        return 0.0

    student_token_set = set(student_tokens)
    matched_count = 0

    for m_token in model_tokens:
        if m_token in student_token_set:
            matched_count += 1
            continue

        best_ratio = 0.0
        for s_token in student_tokens:
            if abs(len(m_token) - len(s_token)) > 3:
                continue
            ratio = SequenceMatcher(None, m_token, s_token).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
            if best_ratio >= 0.8:
                break

        if best_ratio >= 0.8:
            matched_count += 1

    return matched_count / len(model_tokens)


def _get_char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> Counter:
    words = text.split()
    counts = Counter()
    for w in words:
        padded = f" {w} "
        length = len(padded)
        for n in range(n_min, n_max + 1):
            for i in range(length - n + 1):
                counts[padded[i:i + n]] += 1
    return counts


def get_char_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0

    cnt_a = _get_char_ngrams(text_a)
    cnt_b = _get_char_ngrams(text_b)
    if not cnt_a or not cnt_b:
        return 0.0

    intersection = set(cnt_a.keys()) & set(cnt_b.keys())
    if not intersection:
        return 0.0

    dot = sum(cnt_a[k] * cnt_b[k] for k in intersection)
    norm_a = sum(v * v for v in cnt_a.values()) ** 0.5
    norm_b = sum(v * v for v in cnt_b.values()) ** 0.5

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(dot / (norm_a * norm_b))


def get_hybrid_similarity(
    student_text: str, model_text: str, stopwords: set[str]
) -> dict[str, float]:
    semantic = get_cosine_similarity(student_text, model_text)
    keyword = get_keyword_overlap_ratio(student_text, model_text, stopwords)
    char_sim = get_char_similarity(student_text, model_text)

    hybrid = (0.50 * semantic) + (0.25 * keyword) + (0.25 * char_sim)
    hybrid = max(0.0, min(1.0, hybrid))

    return {
        "semantic": semantic,
        "keyword": keyword,
        "char": char_sim,
        "hybrid": hybrid,
    }


def get_batch_hybrid_similarities(
    pairs: list[tuple[str, str]], stopwords: set[str]
) -> list[dict[str, float]]:
    semantic_scores = get_batch_cosine_similarities(pairs)
    results: list[dict[str, float]] = []
    for idx, (student_text, model_text) in enumerate(pairs):
        keyword = get_keyword_overlap_ratio(student_text, model_text, stopwords)
        char_sim = get_char_similarity(student_text, model_text)
        semantic = semantic_scores[idx]
        hybrid = (0.50 * semantic) + (0.25 * keyword) + (0.25 * char_sim)
        hybrid = max(0.0, min(1.0, hybrid))
        results.append(
            {
                "semantic": semantic,
                "keyword": keyword,
                "char": char_sim,
                "hybrid": hybrid,
            }
        )
    return results

