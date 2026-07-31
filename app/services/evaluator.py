from __future__ import annotations

import os
import re
from pathlib import Path
import tempfile
import zipfile
from fastapi import UploadFile

from app.services.ocr_service import extract_text_from_bytes, extract_text_from_upload
from app.services.scoring import calculate_marks
from app.services.semantic_service import get_hybrid_similarity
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
    # 1. Read and parse model answer
    print("[EVAL] Reading model answer (OCR if needed)...")
    model_bytes = Path(model_path).read_bytes()
    model_raw = extract_text_from_bytes(Path(model_path).name, model_bytes)
    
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

    print("[DEBUG] Parsed model questions:")
    for question in model_questions:
        print(
            f"[DEBUG] Model Q{question['q_num']} | Max Marks: {question['max_marks']} | "
            f"Question: {question['question_text']} | Model Answer: {question['model_answer']}"
        )
    print("----------------------------------------")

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
            f"[EVAL] Processing student {idx + 1}/{total_students}: {student_name_hint} "
            f"(OCR + scoring; allow 1-3 min per file)..."
        )
        student_bytes = Path(student_path).read_bytes()
        student_raw = extract_text_from_bytes(Path(student_path).name, student_bytes)
        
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

        print(f"[DEBUG] Parsed student answers for: {student_meta['student_name']}")
        for parsed_q_num, parsed_answer in student_answers.items():
            print(f"[DEBUG] Student Q{parsed_q_num}: {parsed_answer}")
        if not student_answers:
            print("[DEBUG] No student answers were matched to model question numbers.")
        print("----------------------------------------")
        
        # Run OCR quality on the whole student document
        student_clean_full = clean_text(correct_english_text(student_raw), remove_stopwords=False)
        ocr_quality = _estimate_ocr_quality(student_raw, student_clean_full)
        needs_manual_review = ocr_quality < 0.20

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
                student_ans_clean = clean_text(correct_english_text(student_ans), remove_stopwords=False)
                model_ans_clean = clean_text(correct_english_text(q["model_answer"]), remove_stopwords=False)
                
                scores = get_hybrid_similarity(student_ans_clean, model_ans_clean, STOPWORDS)
                similarity = scores["hybrid"]
                
                # Awarded Marks = Semantic Similarity * Maximum Marks
                awarded = similarity * q_max
                # Keep within bounds [0, q_max]
                awarded = max(0.0, min(q_max, round(awarded, 2)))
                
                # Make sure we get integer values where expected or round logically
                q_pct = (awarded / q_max) * 100 if q_max > 0 else 0.0
                remark = determine_remark(awarded / q_max if q_max > 0 else 0.0)
            
            # Print debugging logs for each question as requested
            print(f"[DEBUG] Question Number: {q_num}")
            print(f"[DEBUG] Maximum Marks: {q_max}")
            print(f"[DEBUG] Model Answer: {q['model_answer']}")
            print(f"[DEBUG] Student Answer: {student_ans}")
            print(f"[DEBUG] Semantic Similarity Score: {similarity:.4f}")
            print(f"[DEBUG] Awarded Marks: {awarded}")
            print("----------------------------------------")
            
            main_num, sub_letter = parse_main_q_info(q_num)
            formatted_q_num = f"Q{main_num}({sub_letter})" if (main_num and sub_letter) else f"Q{q_num}"
            questions_eval.append({
                "q_num": formatted_q_num,
                "raw_q_num": q_num,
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
                "scores": scores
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
