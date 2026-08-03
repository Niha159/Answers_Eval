from __future__ import annotations

import os
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# Design Palette: Sleek Slate & Dark Blue theme
FONT_NAME = "Segoe UI"
COLOR_HEADER_BG = "1F4E79"       # Deep Steel Blue
COLOR_HEADER_FG = "FFFFFF"       # White
COLOR_ZEBRA_BG = "F2F6FA"        # Very Light Blue-Gray
COLOR_BORDER = "D9D9D9"          # Light Gray
COLOR_SUMMARY_BG = "E9EDF4"       # Soft Accent Blue-Gray

font_title = Font(name=FONT_NAME, size=14, bold=True, color="1F4E79")
font_section = Font(name=FONT_NAME, size=11, bold=True, color="1F4E79")
font_header = Font(name=FONT_NAME, size=11, bold=True, color=COLOR_HEADER_FG)
font_bold = Font(name=FONT_NAME, size=10, bold=True)
font_regular = Font(name=FONT_NAME, size=10)

fill_header = PatternFill(start_color=COLOR_HEADER_BG, end_color=COLOR_HEADER_BG, fill_type="solid")
fill_zebra = PatternFill(start_color=COLOR_ZEBRA_BG, end_color=COLOR_ZEBRA_BG, fill_type="solid")
fill_summary = PatternFill(start_color=COLOR_SUMMARY_BG, end_color=COLOR_SUMMARY_BG, fill_type="solid")

thin_side = Side(border_style="thin", color=COLOR_BORDER)
double_side = Side(border_style="double", color="1F4E79")

border_cell = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
border_total = Border(top=thin_side, bottom=double_side)

align_left = Alignment(horizontal="left", vertical="center")
align_center = Alignment(horizontal="center", vertical="center")
align_right = Alignment(horizontal="right", vertical="center")


def autofit_columns(ws) -> None:
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            val_str = str(cell.value or '')
            if len(val_str) > max_len:
                max_len = min(len(val_str), 40)
        ws.column_dimensions[col_letter].width = max(max_len + 4, 12)


def generate_individual_student_excel(
    student_name: str,
    usn: str,
    subject: str,
    max_marks: float,
    marks_awarded: float,
    percentage: float,
    performance: str,
    questions_eval: list[dict],
    output_path: Path
) -> None:
    """
    Generate an individual student evaluation Excel workbook.
    questions_eval list contains dicts with:
      - "q_num": str
      - "max_marks": float
      - "marks_awarded": float
      - "percentage": float
      - "remarks": str
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "Student Evaluation"
    ws.views.sheetView[0].showGridLines = True

    # Title
    ws["A1"] = "INDIVIDUAL STUDENT EVALUATION REPORT"
    ws["A1"].font = font_title
    ws.row_dimensions[1].height = 25

    # Section 1: Student Information Header
    ws["A3"] = "Student Information"
    ws["A3"].font = font_section
    
    headers = ["Field", "Value"]
    for col_idx, text in enumerate(headers, 1):
        cell = ws.cell(row=4, column=col_idx, value=text)
        cell.font = font_header
        cell.fill = fill_header
        cell.alignment = align_left
        cell.border = border_cell
    ws.row_dimensions[4].height = 20

    student_info = [
        ("Student Name", student_name),
        ("USN", usn),
        ("Subject", subject),
        ("Total Maximum Marks", max_marks),
        ("Total Marks Awarded", marks_awarded),
        ("Overall Percentage", f"{percentage:.1f}%" if percentage <= 100 else f"{percentage:.1f}"),
        ("Overall Performance", performance)
    ]

    for idx, (field, value) in enumerate(student_info, 5):
        c1 = ws.cell(row=idx, column=1, value=field)
        c2 = ws.cell(row=idx, column=2, value=value)
        c1.font = font_bold
        c2.font = font_regular
        c1.border = border_cell
        c2.border = border_cell
        c1.fill = fill_zebra if idx % 2 == 0 else PatternFill(fill_type=None)
        c2.fill = fill_zebra if idx % 2 == 0 else PatternFill(fill_type=None)
        
        # Alignments
        c1.alignment = align_left
        if isinstance(value, (int, float)):
            c2.alignment = align_right
        else:
            c2.alignment = align_left
        ws.row_dimensions[idx].height = 18

    # Section 2: Question-wise Evaluation
    start_row = 13
    ws.cell(row=start_row - 1, column=1, value="Question-wise Evaluation").font = font_section
    
    q_headers = ["Question No.", "OR Pair", "OR Choice Status", "Maximum Marks", "Marks Awarded", "Percentage", "Remarks", "Evaluation Reason & Missing Concepts"]
    for col_idx, text in enumerate(q_headers, 1):
        cell = ws.cell(row=start_row, column=col_idx, value=text)
        cell.font = font_header
        cell.fill = fill_header
        cell.alignment = align_center if col_idx <= 3 else (align_right if col_idx in [4, 5, 6] else align_left)
        cell.border = border_cell
    ws.row_dimensions[start_row].height = 20

    current_row = start_row + 1
    for idx, q in enumerate(questions_eval):
        or_status = q.get("or_status", "Included in Total")
        pair_label = q.get("pair_label", "-")
        reason_text = q.get("reason", "")
        missing = q.get("missing_concepts", [])
        if missing:
            reason_text += f" [Missing: {', '.join(missing[:3])}]"

        row_vals = [
            q["q_num"],
            pair_label,
            or_status,
            q["max_marks"],
            q["marks_awarded"],
            f"{q['percentage']:.1f}%" if isinstance(q['percentage'], (int, float)) else q['percentage'],
            q["remarks"],
            reason_text
        ]
        for col_idx, val in enumerate(row_vals, 1):
            cell = ws.cell(row=current_row, column=col_idx, value=val)
            cell.font = font_regular
            cell.border = border_cell
            if idx % 2 == 1:
                cell.fill = fill_zebra
                
            # Alignments
            if col_idx == 1:
                cell.alignment = align_center
            elif col_idx in [2, 3]:
                cell.alignment = align_center
            elif col_idx in [4, 5, 6]:
                cell.alignment = align_right
            else:
                cell.alignment = align_left
        ws.row_dimensions[current_row].height = 18
        current_row += 1

    # Total Row in Question table (summing selected OR questions)
    total_row_vals = [
        "Total Marks",
        "-",
        "Selected OR Choice",
        max_marks,
        marks_awarded,
        f"{percentage:.1f}%",
        f"Performance: {performance}",
        "Evaluated with Automated University Grading Rules"
    ]
    for col_idx, val in enumerate(total_row_vals, 1):
        cell = ws.cell(row=current_row, column=col_idx, value=val)
        cell.font = font_bold
        cell.border = border_total
        cell.fill = fill_summary
        if col_idx in [1, 2, 3]:
            cell.alignment = align_center
        elif col_idx in [4, 5, 6]:
            cell.alignment = align_right
        else:
            cell.alignment = align_left
    ws.row_dimensions[current_row].height = 20

    autofit_columns(ws)
    wb.save(output_path)


def generate_consolidated_summary_excel(
    records: list[dict],
    output_path: Path
) -> None:
    """
    Generate a consolidated class summary Excel report.
    records list contains dicts with:
      - "student_name": str
      - "usn": str
      - "subject": str
      - "max_marks": float
      - "marks_awarded": float
      - "percentage": float
      - "grade": str
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "Class Summary"
    ws.views.sheetView[0].showGridLines = True

    # Title
    ws["A1"] = "CONSOLIDATED CLASS SUMMARY REPORT"
    ws["A1"].font = font_title
    ws.row_dimensions[1].height = 25

    headers = [
        "Sl. No.", "USN", "Student Name", "Subject", 
        "Total Maximum Marks", "Marks Awarded", "Percentage", "Grade"
    ]
    
    start_row = 3
    for col_idx, text in enumerate(headers, 1):
        cell = ws.cell(row=start_row, column=col_idx, value=text)
        cell.font = font_header
        cell.fill = fill_header
        cell.alignment = align_center if col_idx in [1, 2, 8] else (align_right if col_idx in [5, 6, 7] else align_left)
        cell.border = border_cell
    ws.row_dimensions[start_row].height = 22

    current_row = start_row + 1
    for idx, rec in enumerate(records, 1):
        row_vals = [
            idx,
            rec.get("usn", ""),
            rec.get("student_name", ""),
            rec.get("subject", ""),
            rec.get("max_marks", 0.0),
            rec.get("marks_awarded", 0.0),
            f"{rec['percentage']:.1f}%" if isinstance(rec.get('percentage'), (int, float)) else rec.get('percentage', ""),
            rec.get("grade", "")
        ]
        for col_idx, val in enumerate(row_vals, 1):
            cell = ws.cell(row=current_row, column=col_idx, value=val)
            cell.font = font_regular
            cell.border = border_cell
            if idx % 2 == 0:
                cell.fill = fill_zebra
                
            # Alignments
            if col_idx in [1, 2, 8]:
                cell.alignment = align_center
            elif col_idx in [5, 6, 7]:
                cell.alignment = align_right
            else:
                cell.alignment = align_left
        ws.row_dimensions[current_row].height = 18
        current_row += 1

    autofit_columns(ws)
    wb.save(output_path)
