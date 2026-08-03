from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

# Database path in dashboard_data
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_DIR = PROJECT_ROOT / "dashboard_data"
DB_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DB_DIR / "eval_cache.db"


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize database tables for OCR caching and evaluation job progress."""
    with _get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS ocr_cache (
                file_hash TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                page_number INTEGER,
                ocr_text TEXT NOT NULL,
                timestamp REAL NOT NULL
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluation_jobs (
                wizard_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                current INTEGER NOT NULL DEFAULT 0,
                total INTEGER NOT NULL DEFAULT 0,
                percentage REAL NOT NULL DEFAULT 0.0,
                current_student TEXT DEFAULT '',
                error TEXT,
                results_json TEXT,
                updated_at REAL NOT NULL
            )
            """
        )
        conn.commit()


# Initialize schema immediately on module load
init_db()


def get_cached_ocr(file_hash: str, page_number: int | None = None) -> str | None:
    """Retrieve cached OCR text by content SHA-256 hash."""
    key = f"{file_hash}:p{page_number}" if page_number is not None else file_hash
    with _get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT ocr_text FROM ocr_cache WHERE file_hash = ?", (key,)
        )
        row = cursor.fetchone()
        if row:
            return row["ocr_text"]
    return None


def save_cached_ocr(
    file_hash: str, filename: str, ocr_text: str, page_number: int | None = None
) -> None:
    """Save OCR text to SQLite cache."""
    key = f"{file_hash}:p{page_number}" if page_number is not None else file_hash
    now = time.time()
    with _get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO ocr_cache (file_hash, filename, page_number, ocr_text, timestamp)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(file_hash) DO UPDATE SET
                ocr_text = excluded.ocr_text,
                timestamp = excluded.timestamp
            """,
            (key, filename, page_number, ocr_text, now),
        )
        conn.commit()


def create_evaluation_job(wizard_id: str, total: int) -> None:
    """Create or reset an evaluation job record."""
    now = time.time()
    with _get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO evaluation_jobs (wizard_id, status, current, total, percentage, current_student, error, results_json, updated_at)
            VALUES (?, 'running', 0, ?, 0.0, '', NULL, NULL, ?)
            ON CONFLICT(wizard_id) DO UPDATE SET
                status = 'running',
                current = 0,
                total = excluded.total,
                percentage = 0.0,
                current_student = '',
                error = NULL,
                results_json = NULL,
                updated_at = excluded.updated_at
            """,
            (wizard_id, max(1, total), now),
        )
        conn.commit()


def update_evaluation_job(
    wizard_id: str,
    current: int,
    total: int,
    current_student: str = "",
    status: str = "running",
    error: str | None = None,
    results_json: str | None = None,
) -> None:
    """Update job progress in DB."""
    now = time.time()
    pct = round((current / max(1, total)) * 100.0, 1) if status != "completed" else 100.0
    with _get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE evaluation_jobs
            SET status = ?,
                current = ?,
                total = ?,
                percentage = ?,
                current_student = ?,
                error = ?,
                results_json = COALESCE(?, results_json),
                updated_at = ?
            WHERE wizard_id = ?
            """,
            (status, current, total, pct, current_student, error, results_json, now, wizard_id),
        )
        conn.commit()


def get_evaluation_job(wizard_id: str) -> dict | None:
    """Retrieve evaluation job progress from DB."""
    with _get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT wizard_id, status, current, total, percentage, current_student, error, results_json, updated_at FROM evaluation_jobs WHERE wizard_id = ?",
            (wizard_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        results = None
        if row["results_json"]:
            try:
                results = json.loads(row["results_json"])
            except Exception:
                results = None

        return {
            "wizard_id": row["wizard_id"],
            "status": row["status"],
            "current": row["current"],
            "total": row["total"],
            "percentage": row["percentage"],
            "current_student": row["current_student"],
            "error": row["error"],
            "results": results,
            "updated_at": row["updated_at"],
        }
