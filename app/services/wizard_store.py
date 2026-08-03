from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

WIZARD_DIR = Path(os.getenv("WIZARD_TMP_DIR", Path(os.getenv("TEMP", ".")) / "answer_eval_wizard"))
WIZARD_DIR.mkdir(parents=True, exist_ok=True)

_STORE: dict[str, "WizardState"] = {}


@dataclass
class WizardState:
    wizard_id: str
    created_at: float
    model_path: str | None = None
    student_paths: list[str] | None = None
    student_usns: list[str] | None = None
    student_names: list[str] | None = None
    full_marks: float | None = None
    question_marks: dict[str, float] | None = None
    results: list[dict] | None = None


def get_or_create_wizard_id(existing: str | None) -> str:
    if existing and existing in _STORE:
        return existing
    wizard_id = uuid.uuid4().hex
    _STORE[wizard_id] = WizardState(wizard_id=wizard_id, created_at=time.time())
    return wizard_id


def get_state(wizard_id: str) -> WizardState | None:
    return _STORE.get(wizard_id)


def clear_state(wizard_id: str) -> None:
    state = _STORE.pop(wizard_id, None)
    if not state:
        return
    paths = []
    if state.model_path:
        paths.append(state.model_path)
    if state.student_paths:
        paths.extend(state.student_paths)
    for p in paths:
        try:
            Path(p).unlink(missing_ok=True)  # py310 supports missing_ok
        except Exception:
            pass


def _safe_filename(name: str) -> str:
    # keep it simple: avoid path traversal and weird chars
    name = name.replace("\\", "_").replace("/", "_").strip()
    return name or "upload"


def put_model_file(wizard_id: str, filename: str, content: bytes) -> str:
    state = _STORE[wizard_id]
    clear_files_only(state)
    dest = WIZARD_DIR / f"{wizard_id}__model__{_safe_filename(filename)}"
    dest.write_bytes(content)
    state.model_path = str(dest)
    return state.model_path


def put_student_files(wizard_id: str, files: list[tuple[str, bytes]]) -> list[str]:
    state = _STORE[wizard_id]
    # remove prior student files only
    if state.student_paths:
        for p in state.student_paths:
            try:
                Path(p).unlink(missing_ok=True)
            except Exception:
                pass
    paths: list[str] = []
    for idx, (filename, content) in enumerate(files):
        dest = WIZARD_DIR / f"{wizard_id}__student_{idx:03d}__{_safe_filename(filename)}"
        dest.write_bytes(content)
        paths.append(str(dest))
    state.student_paths = paths
    state.student_usns = None
    state.student_names = None
    return paths


def set_student_usns(wizard_id: str, usns: list[str]) -> None:
    state = _STORE[wizard_id]
    state.student_usns = usns


def set_student_names(wizard_id: str, names: list[str]) -> None:
    state = _STORE[wizard_id]
    state.student_names = names


def set_full_marks(wizard_id: str, full_marks: float) -> None:
    _STORE[wizard_id].full_marks = float(full_marks)


def clear_files_only(state: WizardState) -> None:
    if state.model_path:
        try:
            Path(state.model_path).unlink(missing_ok=True)
        except Exception:
            pass
        state.model_path = None
    if state.student_paths:
        for p in state.student_paths:
            try:
                Path(p).unlink(missing_ok=True)
            except Exception:
                pass
        state.student_paths = None


def gc(max_age_seconds: int = 60 * 60) -> None:
    now = time.time()
    stale = [wid for wid, st in _STORE.items() if now - st.created_at > max_age_seconds]
    for wid in stale:
        clear_state(wid)

