from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "dashboard_data"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_CSV = RESULTS_DIR / "all_results.csv"


def archive_results(results: list[dict], full_marks: float) -> str:
    rows = _build_rows(results, full_marks)
    _append_rows(RESULTS_CSV, _fieldnames(), rows)
    return str(RESULTS_CSV)


def get_results_records() -> list[dict]:
    if not RESULTS_CSV.exists():
        return []
    with RESULTS_CSV.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for idx, row in enumerate(rows):
        row["__idx"] = str(idx)
    return rows


def get_results_csv_path() -> Path:
    return RESULTS_CSV


def delete_results_by_indices(indices: list[int]) -> int:
    if not RESULTS_CSV.exists():
        return 0
    with RESULTS_CSV.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys()) if rows else _fieldnames()

    keep_rows = [row for idx, row in enumerate(rows) if idx not in set(indices)]
    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in keep_rows:
            writer.writerow(row)
    return len(rows) - len(keep_rows)


def _append_rows(csv_path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _build_rows(results: list[dict], full_marks: float) -> list[dict]:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return [
        {
            "timestamp": now,
            "usn": item.get("usn", ""),
            "similarity": item.get("similarity", ""),
            "marks": item.get("marks", ""),
            "full_marks": full_marks,
        }
        for item in results
    ]


def _fieldnames() -> list[str]:
    return ["timestamp", "usn", "similarity", "marks", "full_marks"]

