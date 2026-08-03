import asyncio
import json
import os
import re
from pathlib import Path
import tempfile
import zipfile
from fastapi import UploadFile

from app.services.db_service import create_evaluation_job, update_evaluation_job
from app.services.ocr_service import (
    extract_text_from_bytes,
    extract_text_from_paths_parallel,
    extract_text_from_upload,
)
from app.services.scoring import calculate_marks
from app.services.semantic_service import get_batch_hybrid_similarities, get_hybrid_similarity
from app.services.text_correction import correct_english_text
from app.services.text_utils import STOPWORDS, clean_text

from app.services.question_parser import (
    parse_metadata,
    parse_model_questions,
    parse_student_answers,
)
from app.services.excel_service import (
    generate_individual_student_excel,
    generate_consolidated_summary_excel,
)

# Project roots and directory setups
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "dashboard_data" / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
DEBUG_EVAL = os.getenv("DEBUG_EVAL", "").strip().lower() in {"1", "true", "yes"}


def _debug(message: str) -> None:
    if DEBUG_EVAL:
        print(message)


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


def determine_performance(percentage: float) -> str:
    if percentage >= 90.0:
        return "Very Good"  # Rahul Kumar: 90% -> Very Good
    if percentage >= 80.0:
        return "Very Good"  # Ananya Rao: 85% -> Very Good
    if percentage >= 60.0:
        return "Good"       # Ravi Shetty: 65% -> Good
    if percentage >= 45.0:
        return "Satisfactory"
    return "Needs Improvement"


def determine_grade(percentage: float) -> str:
    # 90% -> A, 85% -> A, 65% -> B
    if percentage >= 80.0:
        return "A"
    if percentage >= 60.0:
        return "B"
    if percentage >= 50.0:
        return "C"
    if percentage >= 40.0:
        return "D"
    return "F"


def determine_remark(score_ratio: float) -> str:
    if score_ratio >= 0.95:
        return "Correct Answer"
    if score_ratio >= 0.85:
        return "Excellent Answer"
    if score_ratio >= 0.78:
        return "Missing one key point"
    if score_ratio >= 0.65:
        return "One important point missing"
    if score_ratio >= 0.45:
        return "Partially correct, key details missing"
    if score_ratio >= 0.25:
        return "Incomplete / incorrect answer"
    return "Incorrect answer"


def generate_question_feedback(
    question_text: str,
    model_answer: str,
    student_answer: str,
    expected_concepts: list[str],
    keywords: list[str],
    awarded: float,
    max_marks: float,
    similarity: float,
    ocr_quality: float,
) -> dict:
    ratio = awarded / max_marks if max_marks > 0 else 0.0
    
    if not student_answer.strip():
        return {
            "reason": "No student answer detected for this question.",
            "strengths": [],
            "weaknesses": ["Answer is completely blank or unreadable."],
            "missing_concepts": expected_concepts[:3] if expected_concepts else ["Full answer explanation missing."],
            "confidence_score": 1.0,
        }

    student_lower = student_answer.lower()
    matched_kw = [kw for kw in keywords if kw.lower() in student_lower]
    missing_kw = [kw for kw in keywords if kw.lower() not in student_lower]
    
    strengths = []
    weaknesses = []
    
    if ratio >= 0.85:
        strengths.append("Demonstrates comprehensive understanding of core concepts.")
        if matched_kw:
            strengths.append(f"Correctly used key terminology: {', '.join(matched_kw[:4])}.")
        reason = f"Excellent answer. Captures essential concepts with high semantic alignment ({similarity:.0%})."
    elif ratio >= 0.60:
        strengths.append("Understands main idea and provides partially correct explanation.")
        if matched_kw:
            strengths.append(f"Included key terms: {', '.join(matched_kw[:3])}.")
        if missing_kw:
            weaknesses.append(f"Missing key concepts/terms: {', '.join(missing_kw[:3])}.")
        reason = f"Good answer. Covers primary points but omits some details ({similarity:.0%} similarity)."
    elif ratio >= 0.30:
        if matched_kw:
            strengths.append(f"Identified basic term(s): {', '.join(matched_kw[:2])}.")
        weaknesses.append("Incomplete answer; lacks key technical depth and required reasoning.")
        reason = f"Partial credit awarded. Answer touches upon topic but lacks detailed conceptual accuracy."
    else:
        weaknesses.append("Significant conceptual gaps or incorrect reasoning.")
        if missing_kw:
            weaknesses.append(f"Failed to mention required concepts: {', '.join(missing_kw[:3])}.")
        reason = f"Incorrect or minimal response. Does not adequately match model answer key."

    missing_concepts = missing_kw[:4] if missing_kw else []
    confidence = max(0.5, min(0.99, (0.7 * ocr_quality) + (0.3 * similarity)))

    return {
        "reason": reason,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "missing_concepts": missing_concepts,
        "confidence_score": round(confidence, 2),
    }


def parse_main_q_info(q_num_str: str) -> tuple[int | None, str]:
    """
    Extract main question number and subquestion letter.
    Supports formats like '1a', '1(a)', '1.a', '1 (a)', '2b', '2(b)', '10(a)'
    """
    cleaned = str(q_num_str).strip().lower()
    if cleaned.startswith("q"):
        cleaned = cleaned[1:].strip()
    match = re.match(r"^(\d+)\s*[\(\.\-_]?\s*([a-z])?\s*[\)]?$", cleaned)
    if match:
        main_num = int(match.group(1))
        sub = match.group(2) or ""
        return main_num, sub
    return None, ""


def get_or_pair_info(q_num_str: str) -> tuple[int, str, str]:
    """
    Returns (pair_id, pair_label, option_label).
    Pairs:
    1(a),1(b) OR 2(a),2(b) -> Pair 1
    3(a),3(b) OR 4(a),4(b) -> Pair 2
    5(a),5(b) OR 6(a),6(b) -> Pair 3
    7(a),7(b) OR 8(a),8(b) -> Pair 4
    9(a),9(b) OR 10(a),10(b) -> Pair 5
    """
    main_num, _ = parse_main_q_info(q_num_str)
    if main_num is not None:
        pair_id = (main_num + 1) // 2
        option_label = "A" if (main_num % 2 != 0) else "B"
        q_a_num = (pair_id * 2) - 1
        q_b_num = pair_id * 2
        pair_label = f"Pair {pair_id} ({q_a_num}(a)/{q_a_num}(b) OR {q_b_num}(a)/{q_b_num}(b))"
        return pair_id, pair_label, option_label

    return 0, "Other Questions", "A"


def calculate_or_paper_max_marks(model_questions: list[dict], full_marks: float) -> float:
    """
    Calculates total paper max marks by considering OR choices across active question pairs.
    """
    pairs: dict[int, dict[str, float]] = {}
    for q in model_questions:
        pair_id, _, option_label = get_or_pair_info(q["q_num"])
        q_max = q["max_marks"] or 0.0
        if pair_id not in pairs:
            pairs[pair_id] = {"A": 0.0, "B": 0.0}
        pairs[pair_id][option_label] += q_max

    total_max = 0.0
    for pid, opts in pairs.items():
        if opts["B"] > 0:
            total_max += max(opts["A"], opts["B"])
        else:
            total_max += opts["A"]

    if total_max <= 0:
        return full_marks
    return round(total_max, 2)


def evaluate_answers_from_paths(
    model_path: str,
    student_paths: list[str],
    full_marks: float,
    student_usns: list[str] | None = None,
    student_names: list[str] | None = None,
    wizard_id: str = "default_run"
) -> list[dict]:
    # 1. OCR model + all student files in parallel
    print("[EVAL] Reading answer sheets (OCR)...")
    ocr_jobs: list[tuple[str, bytes]] = [
        (Path(model_path).name, Path(model_path).read_bytes())
    ]
    for student_path in student_paths:
        ocr_jobs.append((Path(student_path).name, Path(student_path).read_bytes()))

    ocr_text_by_name = extract_text_from_paths_parallel(ocr_jobs)
    model_raw = ocr_text_by_name.get(Path(model_path).name, "")
    
    # Extract subject from model header if available
    model_meta = parse_metadata(model_raw, default_subject="Social Science")
    model_subject = model_meta["subject"]
    
    model_questions = parse_model_questions(model_raw)
    if not model_questions:
        # Fallback: entire model answer as Q1
        model_questions = [{
            "q_num": "1",
            "question_text": "Question 1",
            "model_answer": model_raw,
            "max_marks": full_marks
        }]

    print(f"[EVAL] Parsed {len(model_questions)} model question(s).")
    _debug("[DEBUG] Parsed model questions:")
    for question in model_questions:
        _debug(
            f"[DEBUG] Model Q{question['q_num']} | Max Marks: {question['max_marks']} | "
            f"Question: {question['question_text']} | Model Answer: {question['model_answer']}"
        )
    _debug("----------------------------------------")

    # 2. Distribute max marks if some are missing
    total_specified = sum(q["max_marks"] for q in model_questions if q["max_marks"] is not None)
    unmarked_qs = [q for q in model_questions if q["max_marks"] is None]
    if unmarked_qs:
        remaining_marks = max(0.0, full_marks - total_specified)
        allocated = round(remaining_marks / len(unmarked_qs), 2)
        for q in unmarked_qs:
            q["max_marks"] = allocated
            
    # Re-calculate final max marks for the paper using OR choice rules
    calculated_total_max_marks = calculate_or_paper_max_marks(model_questions, full_marks)

    # Prepare run directory
    run_dir = RUNS_DIR / wizard_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Pre-clean model answers once for fast similarity calculations
    for q in model_questions:
        q["clean_model_answer"] = clean_text(correct_english_text(q["model_answer"]), remove_stopwords=False)

    results: list[dict] = []
    class_summary_records = []

    total_students = len(student_paths)
    for idx, student_path in enumerate(student_paths):
        student_name_hint = (
            student_names[idx]
            if student_names and idx < len(student_names)
            else Path(student_path).stem
        )
        print(
            f"[EVAL] Scoring student {idx + 1}/{total_students}: {student_name_hint}..."
        )
        update_evaluation_job(
            wizard_id,
            current=idx + 1,
            total=total_students,
            current_student=student_name_hint,
            status="running",
        )
        student_raw = ocr_text_by_name.get(Path(student_path).name, "")
        
        # Parse student name, USN, and Subject
        provided_usn = student_usns[idx] if student_usns and idx < len(student_usns) else ""
        provided_name = student_names[idx] if student_names and idx < len(student_names) else ""
        student_meta = parse_metadata(
            student_raw,
            default_name=provided_name or Path(student_path).stem.replace("_", " ").title(),
            default_usn=provided_usn or f"4SF22CS{idx+1:03d}",
            default_subject=model_subject
        )
        if provided_name:
            student_meta["student_name"] = provided_name
        
        # Parse student answers by question
        valid_q_nums = {q["q_num"] for q in model_questions}
        student_answers = parse_student_answers(student_raw, valid_q_nums)

        _debug(f"[DEBUG] Parsed student answers for: {student_meta['student_name']}")
        for parsed_q_num, parsed_answer in student_answers.items():
            _debug(f"[DEBUG] Student Q{parsed_q_num}: {parsed_answer}")
        if not student_answers:
            _debug("[DEBUG] No student answers were matched to model question numbers.")
        _debug("----------------------------------------")
        
        # Run OCR quality on the whole student document
        student_clean_full = clean_text(correct_english_text(student_raw), remove_stopwords=False)
        ocr_quality = _estimate_ocr_quality(student_raw, student_clean_full)
        needs_manual_review = ocr_quality < 0.20

        cleaned_student_answers: dict[str, str] = {}
        for q_num, student_ans in student_answers.items():
            if student_ans.strip():
                cleaned_student_answers[q_num] = clean_text(
                    correct_english_text(student_ans), remove_stopwords=False
                )

        similarity_pairs: list[tuple[str, str]] = []
        similarity_index: dict[str, int] = {}
        for q in model_questions:
            q_num = q["q_num"]
            student_ans = student_answers.get(q_num, "").strip()
            if student_ans and not needs_manual_review:
                similarity_index[q_num] = len(similarity_pairs)
                similarity_pairs.append(
                    (cleaned_student_answers.get(q_num, ""), q["clean_model_answer"])
                )

        batch_scores = get_batch_hybrid_similarities(similarity_pairs, STOPWORDS)

        questions_eval = []

        for q in model_questions:
            q_num = q["q_num"]
            q_max = q["max_marks"]
            pair_id, pair_label, option_label = get_or_pair_info(q_num)
            student_ans = student_answers.get(q_num, "").strip()
            
            if not student_ans or needs_manual_review:
                awarded = 0.0
                q_pct = 0.0
                remark = "Answer missing or question not answered" if not student_ans else "Manual review needed (low OCR quality)"
                similarity = 0.0
                scores = {"semantic": 0.0, "keyword": 0.0, "char": 0.0, "hybrid": 0.0}
            else:
                student_ans_clean = cleaned_student_answers.get(q_num, "")
                model_ans_clean = q["clean_model_answer"]
                pair_idx = similarity_index.get(q_num)
                scores = batch_scores[pair_idx] if pair_idx is not None else get_hybrid_similarity(
                    student_ans_clean, model_ans_clean, STOPWORDS
                )
                similarity = scores["hybrid"]
                
                # Awarded Marks = Semantic Similarity * Maximum Marks
                awarded = similarity * q_max
                # Keep within bounds [0, q_max]
                awarded = max(0.0, min(q_max, round(awarded, 2)))
                
                # Make sure we get integer values where expected or round logically
                q_pct = (awarded / q_max) * 100 if q_max > 0 else 0.0
                remark = determine_remark(awarded / q_max if q_max > 0 else 0.0)
            
            _debug(f"[DEBUG] Question Number: {q_num}")
            _debug(f"[DEBUG] Maximum Marks: {q_max}")
            _debug(f"[DEBUG] Model Answer: {q['model_answer']}")
            _debug(f"[DEBUG] Student Answer: {student_ans}")
            _debug(f"[DEBUG] Semantic Similarity Score: {similarity:.4f}")
            _debug(f"[DEBUG] Awarded Marks: {awarded}")
            _debug("----------------------------------------")
            
            main_num, sub_letter = parse_main_q_info(q_num)
            formatted_q_num = f"Q{main_num}({sub_letter})" if (main_num and sub_letter) else f"Q{q_num}"

            expected_concepts = q.get("expected_concepts", [])
            keywords = q.get("keywords", [])
            feedback = generate_question_feedback(
                question_text=q["question_text"],
                model_answer=q["model_answer"],
                student_answer=student_ans,
                expected_concepts=expected_concepts,
                keywords=keywords,
                awarded=awarded,
                max_marks=q_max,
                similarity=similarity,
                ocr_quality=ocr_quality,
            )

            questions_eval.append({
                "q_num": formatted_q_num,
                "raw_q_num": q_num,
                "sub_q": q.get("sub_q", sub_letter),
                "pair_id": pair_id,
                "pair_label": pair_label,
                "option_label": option_label,
                "is_selected_for_total": True,
                "or_status": "Included in Total",
                "question_text": q["question_text"],
                "model_answer": q["model_answer"],
                "student_answer": student_ans,
                "max_marks": q_max,
                "marks_awarded": awarded,
                "percentage": q_pct,
                "remarks": remark,
                "similarity": similarity,
                "scores": scores,
                "keywords": keywords,
                "expected_concepts": expected_concepts,
                "difficulty": q.get("difficulty", "Medium"),
                "question_type": q.get("question_type", "Conceptual"),
                "learning_outcomes": q.get("learning_outcomes", ""),
                "reason": feedback["reason"],
                "strengths": feedback["strengths"],
                "weaknesses": feedback["weaknesses"],
                "missing_concepts": feedback["missing_concepts"],
                "confidence_score": feedback["confidence_score"],
            })

        # Apply Best-of OR Pair selection for student total marks
        pair_groups: dict[int, list[dict]] = {}
        for q in questions_eval:
            pid = q["pair_id"]
            if pid not in pair_groups:
                pair_groups[pid] = []
            pair_groups[pid].append(q)

        for pid, q_list in pair_groups.items():
            opt_a = [q for q in q_list if q["option_label"] == "A"]
            opt_b = [q for q in q_list if q["option_label"] == "B"]
            
            score_a = sum(q["marks_awarded"] for q in opt_a)
            score_b = sum(q["marks_awarded"] for q in opt_b)

            if opt_b:
                if score_b > score_a:
                    selected_opt = "B"
                else:
                    selected_opt = "A"

                for q in opt_a:
                    if selected_opt == "A":
                        q["is_selected_for_total"] = True
                        q["or_status"] = "Included in Total"
                    else:
                        q["is_selected_for_total"] = False
                        q["or_status"] = "Excluded (Lower OR Score)"

                for q in opt_b:
                    if selected_opt == "B":
                        q["is_selected_for_total"] = True
                        q["or_status"] = "Included in Total"
                    else:
                        q["is_selected_for_total"] = False
                        q["or_status"] = "Excluded (Lower OR Score)"
            else:
                for q in opt_a:
                    q["is_selected_for_total"] = True
                    q["or_status"] = "Included in Total"

        total_awarded = round(sum(q["marks_awarded"] for q in questions_eval if q["is_selected_for_total"]), 2)
        overall_pct = (total_awarded / calculated_total_max_marks) * 100 if calculated_total_max_marks > 0 else 0.0
        overall_pct = round(overall_pct, 2)
        performance = determine_performance(overall_pct)
        grade = determine_grade(overall_pct)

        # Generate individual student excel sheet
        safe_student_name = "".join(c for c in student_meta["student_name"] if c.isalnum() or c in " _-").strip()
        safe_usn = "".join(c for c in student_meta["usn"] if c.isalnum() or c in " _-").strip()
        excel_filename = f"{safe_student_name.replace(' ', '_')}_{safe_usn}.xlsx"
        student_excel_path = run_dir / excel_filename
        
        generate_individual_student_excel(
            student_name=student_meta["student_name"],
            usn=student_meta["usn"],
            subject=student_meta["subject"],
            max_marks=calculated_total_max_marks,
            marks_awarded=total_awarded,
            percentage=overall_pct,
            performance=performance,
            questions_eval=questions_eval,
            output_path=student_excel_path
        )

        results.append({
            "usn": student_meta["usn"],
            "student_name": student_meta["student_name"],
            "student_file": Path(student_path).name,
            "subject": student_meta["subject"],
            "ocr_quality": round(ocr_quality, 4),
            "needs_manual_review": needs_manual_review,
            "total_max_marks": calculated_total_max_marks,
            "total_marks_awarded": total_awarded,
            "overall_percentage": overall_pct,
            "overall_performance": performance,
            "grade": grade,
            "questions": questions_eval,
            "excel_path": str(student_excel_path),
            "excel_filename": excel_filename
        })

        class_summary_records.append({
            "student_name": student_meta["student_name"],
            "usn": student_meta["usn"],
            "subject": student_meta["subject"],
            "max_marks": calculated_total_max_marks,
            "marks_awarded": total_awarded,
            "percentage": overall_pct,
            "grade": grade
        })

    # Generate consolidated summary Excel sheet
    summary_excel_path = run_dir / "class_summary.xlsx"
    generate_consolidated_summary_excel(class_summary_records, summary_excel_path)

    # Generate ZIP of all student excels
    zip_path = run_dir / "student_evaluations.zip"
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for res in results:
            p = Path(res["excel_path"])
            if p.exists():
                zipf.write(p, arcname=p.name)

    # Add paths to results for easy route access
    for res in results:
        res["summary_excel_path"] = str(summary_excel_path)
        res["student_zip_path"] = str(zip_path)

    return results


async def evaluate_answers(
    model_answer: UploadFile, student_answers: list[UploadFile], full_marks: float
) -> list[dict]:
    """
    Keep async version compatible by writing uploaded files to temporary paths and evaluating.
    """
    # Create temp directory
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_model = Path(tmpdir) / model_answer.filename
        tmp_model.write_bytes(await model_answer.read())
        
        tmp_students = []
        for s in student_answers:
            p = Path(tmpdir) / s.filename
            p.write_bytes(await s.read())
            tmp_students.append(str(p))
            
        return evaluate_answers_from_paths(
            model_path=str(tmp_model),
            student_paths=tmp_students,
            full_marks=full_marks,
            wizard_id="direct_run"
        )


async def evaluate_answers_async(
    model_path: str,
    student_paths: list[str],
    full_marks: float,
    student_usns: list[str] | None = None,
    student_names: list[str] | None = None,
    wizard_id: str = "default_run",
) -> list[dict]:
    """
    Asynchronous evaluation wrapper for background tasks and progress tracking.
    """
    total_students = len(student_paths)
    create_evaluation_job(wizard_id, total_students)

    try:
        results = await asyncio.to_thread(
            evaluate_answers_from_paths,
            model_path=model_path,
            student_paths=student_paths,
            full_marks=full_marks,
            student_usns=student_usns,
            student_names=student_names,
            wizard_id=wizard_id,
        )

        from app.services.results_archive import archive_results

        archive_results(results, full_marks)

        results_json = json.dumps(results, default=str)
        update_evaluation_job(
            wizard_id,
            current=total_students,
            total=total_students,
            current_student="Evaluation Complete",
            status="completed",
            results_json=results_json,
        )
        return results
    except Exception as exc:  # noqa: BLE001
        update_evaluation_job(
            wizard_id,
            current=0,
            total=total_students,
            status="failed",
            error=str(exc),
        )
        raise exc
