from __future__ import annotations

from pathlib import Path

from fastapi import UploadFile

from app.services.ocr_service import extract_text_from_bytes, extract_text_from_upload
from app.services.scoring import calculate_marks
from app.services.semantic_service import get_hybrid_similarity
from app.services.text_correction import correct_english_text
from app.services.text_utils import STOPWORDS, clean_text


def _estimate_ocr_quality(raw_text: str, cleaned_text: str) -> float:
    tokens = cleaned_text.split()
    if not tokens:
        return 0.0

    valid_tokens = [t for t in tokens if any(ch.isalpha() for ch in t)]
    if not valid_tokens:
        return 0.0

    total_chars = sum(len(t) for t in tokens)
    alpha_chars = sum(ch.isalpha() for ch in cleaned_text)
    alpha_ratio = alpha_chars / max(total_chars, 1)

    meaningful_tokens = [t for t in valid_tokens if len(t) >= 2]
    meaningful_ratio = len(meaningful_tokens) / max(len(tokens), 1)

    vowel_tokens = [t for t in valid_tokens if any(v in t for v in "aeiou")]
    vowel_ratio = len(vowel_tokens) / max(len(valid_tokens), 1)

    unique_ratio = len(set(valid_tokens)) / max(len(valid_tokens), 1)
    length_score = min(len(valid_tokens) / 40.0, 1.0)

    score = (
        (0.30 * alpha_ratio)
        + (0.25 * meaningful_ratio)
        + (0.20 * vowel_ratio)
        + (0.15 * unique_ratio)
        + (0.10 * length_score)
    )
    return max(0.0, min(1.0, score))


async def evaluate_answers(
    model_answer: UploadFile, student_answers: list[UploadFile], full_marks: float
) -> list[dict]:
    model_raw = await extract_text_from_upload(model_answer)
    model_corrected = correct_english_text(model_raw)
    model_clean = clean_text(model_corrected, remove_stopwords=False)

    if not model_clean.strip():
        raise ValueError("Model answer text could not be extracted from the file.")

    results: list[dict] = []
    for student_file in student_answers:
        student_raw = await extract_text_from_upload(student_file)
        student_corrected = correct_english_text(student_raw)
        student_clean = clean_text(student_corrected, remove_stopwords=False)
        ocr_quality = _estimate_ocr_quality(student_raw, student_clean)
        needs_manual_review = ocr_quality < 0.20

        if student_clean.strip() and not needs_manual_review:
            scores = get_hybrid_similarity(student_clean, model_clean, STOPWORDS)
            similarity = scores["hybrid"]
        else:
            scores = {"semantic": 0.0, "keyword": 0.0, "char": 0.0, "hybrid": 0.0}
            similarity = 0.0

        if needs_manual_review:
            marks = "-"
            band = "Manual review needed (low OCR quality)"
        else:
            marks, band = calculate_marks(similarity, full_marks)
        results.append(
            {
                "student_file": student_file.filename,
                "similarity": round(similarity, 4),
                "semantic_similarity": round(scores["semantic"], 4),
                "keyword_overlap": round(scores["keyword"], 4),
                "char_similarity": round(scores["char"], 4),
                "band": band,
                "marks": marks,
                "student_raw_text": student_raw.strip(),
                "student_corrected_text": student_corrected.strip(),
                "student_text": student_clean,
                "ocr_quality": round(ocr_quality, 4),
                "needs_manual_review": needs_manual_review,
            }
        )

    return results


def evaluate_answers_from_paths(
    model_path: str,
    student_paths: list[str],
    full_marks: float,
    student_usns: list[str] | None = None,
) -> list[dict]:
    model_bytes = Path(model_path).read_bytes()
    model_raw = extract_text_from_bytes(Path(model_path).name, model_bytes)
    model_corrected = correct_english_text(model_raw)
    model_clean = clean_text(model_corrected, remove_stopwords=False)

    if not model_clean.strip():
        raise ValueError("Model answer text could not be extracted from the file.")

    results: list[dict] = []
    for idx, student_path in enumerate(student_paths):
        student_bytes = Path(student_path).read_bytes()
        student_raw = extract_text_from_bytes(Path(student_path).name, student_bytes)
        student_corrected = correct_english_text(student_raw)
        student_clean = clean_text(student_corrected, remove_stopwords=False)
        ocr_quality = _estimate_ocr_quality(student_raw, student_clean)
        needs_manual_review = ocr_quality < 0.20

        if student_clean.strip() and not needs_manual_review:
            scores = get_hybrid_similarity(student_clean, model_clean, STOPWORDS)
            similarity = scores["hybrid"]
        else:
            scores = {"semantic": 0.0, "keyword": 0.0, "char": 0.0, "hybrid": 0.0}
            similarity = 0.0

        if needs_manual_review:
            marks = "-"
            band = "Manual review needed (low OCR quality)"
        else:
            marks, band = calculate_marks(similarity, full_marks)
        results.append(
            {
                "usn": (student_usns[idx] if student_usns and idx < len(student_usns) else ""),
                "student_file": Path(student_path).name,
                "similarity": round(similarity, 4),
                "semantic_similarity": round(scores["semantic"], 4),
                "keyword_overlap": round(scores["keyword"], 4),
                "char_similarity": round(scores["char"], 4),
                "band": band,
                "marks": marks,
                "student_raw_text": student_raw.strip(),
                "student_corrected_text": student_corrected.strip(),
                "student_text": student_clean,
                "ocr_quality": round(ocr_quality, 4),
                "needs_manual_review": needs_manual_review,
            }
        )

    return results
