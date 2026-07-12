import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file before other imports
load_dotenv()

from fastapi import FastAPI, File, Form, Request, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.services.evaluator import evaluate_answers, evaluate_answers_from_paths, RUNS_DIR
from app.services.results_archive import (
    archive_results,
    delete_results_by_indices,
    get_results_csv_path,
    get_results_records,
)
from app.services.wizard_store import (
    gc as wizard_gc,
    get_or_create_wizard_id,
    get_state,
    put_model_file,
    put_student_files,
    set_student_usns,
    set_student_names,
    set_full_marks,
)

app = FastAPI(title="Student Descriptive Answer Evaluation System")

app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")

def check_gemini_key() -> bool:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key and "your_gemini_api_key" not in key)

templates.env.globals["has_gemini_key"] = check_gemini_key

WIZARD_COOKIE = "answer_eval_wizard_id"


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    wizard_gc()
    return templates.TemplateResponse(
        request,
        "landing.html",
        {"request": request},
    )


@app.get("/dashboard/results", response_class=HTMLResponse)
async def dashboard_results(request: Request) -> HTMLResponse:
    records = get_results_records()
    return templates.TemplateResponse(
        request,
        "dashboard_results.html",
        {"request": request, "records": records, "message": None},
    )


@app.post("/dashboard/results/delete", response_class=HTMLResponse)
async def dashboard_results_delete(
    request: Request, selected_rows: list[str] | None = Form(None)
) -> HTMLResponse:
    raw = selected_rows or []
    indices: list[int] = []
    for value in raw:
        try:
            indices.append(int(value))
        except ValueError:
            continue
    deleted_count = delete_results_by_indices(indices)
    records = get_results_records()
    message = f"Deleted {deleted_count} selected result(s)." if deleted_count else "No rows selected."
    return templates.TemplateResponse(
        request,
        "dashboard_results.html",
        {"request": request, "records": records, "message": message},
    )


@app.get("/dashboard/results/download")
async def dashboard_results_download() -> FileResponse:
    from app.services.results_archive import _migrate_csv_if_needed
    _migrate_csv_if_needed()
    csv_path = get_results_csv_path()
    if not csv_path.exists():
        csv_path.write_text("timestamp,usn,student_name,similarity,marks,full_marks\n", encoding="utf-8")
    return FileResponse(path=str(csv_path), filename="all_results.csv", media_type="text/csv")


@app.get("/wizard/model", response_class=HTMLResponse)
async def wizard_model_get(request: Request) -> HTMLResponse:
    wizard_gc()
    wizard_id = get_or_create_wizard_id(request.cookies.get(WIZARD_COOKIE))
    state = get_state(wizard_id)
    resp = templates.TemplateResponse(
        request,
        "step_model.html",
        {"request": request, "wizard_id": wizard_id, "state": state},
    )
    resp.set_cookie(WIZARD_COOKIE, wizard_id, httponly=True, samesite="lax")
    return resp


@app.post("/wizard/model", response_class=HTMLResponse)
async def wizard_model_post(
    request: Request, model_answer: UploadFile = File(...)
) -> HTMLResponse:
    wizard_gc()
    wizard_id = get_or_create_wizard_id(request.cookies.get(WIZARD_COOKIE))
    content = await model_answer.read()
    put_model_file(wizard_id, model_answer.filename or "model", content)
    state = get_state(wizard_id)
    resp = templates.TemplateResponse(
        request,
        "step_students.html",
        {"request": request, "wizard_id": wizard_id, "state": state, "error": None},
    )
    resp.set_cookie(WIZARD_COOKIE, wizard_id, httponly=True, samesite="lax")
    return resp


@app.get("/wizard/students", response_class=HTMLResponse)
async def wizard_students_get(request: Request) -> HTMLResponse:
    wizard_gc()
    wizard_id = get_or_create_wizard_id(request.cookies.get(WIZARD_COOKIE))
    state = get_state(wizard_id)
    usn_list = "\n".join(state.student_usns) if state and state.student_usns else ""
    name_list = "\n".join(state.student_names) if state and state.student_names else ""
    resp = templates.TemplateResponse(
        request,
        "step_students.html",
        {
            "request": request, 
            "wizard_id": wizard_id, 
            "state": state, 
            "error": None,
            "usn_list": usn_list,
            "name_list": name_list,
        },
    )
    resp.set_cookie(WIZARD_COOKIE, wizard_id, httponly=True, samesite="lax")
    return resp


@app.post("/wizard/students", response_class=HTMLResponse)
async def wizard_students_post(
    request: Request,
    student_answers: list[UploadFile] = File(...),
    usn_list: str = Form(""),
    name_list: str = Form(""),
) -> HTMLResponse:
    wizard_gc()
    wizard_id = get_or_create_wizard_id(request.cookies.get(WIZARD_COOKIE))
    files: list[tuple[str, bytes]] = []
    for f in student_answers:
        files.append((f.filename or "student", await f.read()))

    raw_usns = [u.strip() for u in usn_list.replace(",", "\n").splitlines() if u.strip()]
    if raw_usns and len(raw_usns) != len(files):
        state = get_state(wizard_id)
        return templates.TemplateResponse(
            request,
            "step_students.html",
            {
                "request": request,
                "wizard_id": wizard_id,
                "state": state,
                "error": f"USN count ({len(raw_usns)}) must match uploaded files ({len(files)}).",
                "usn_list": usn_list,
                "name_list": name_list,
            },
        )

    raw_names = []
    if name_list.strip():
        parts = name_list.replace(",", "\n").splitlines()
        raw_names = [p.strip() for p in parts]
        while raw_names and not raw_names[-1]:
            raw_names.pop()
        
        if len(raw_names) < len(files):
            raw_names += [""] * (len(files) - len(raw_names))
        elif len(raw_names) > len(files):
            state = get_state(wizard_id)
            return templates.TemplateResponse(
                request,
                "step_students.html",
                {
                    "request": request,
                    "wizard_id": wizard_id,
                    "state": state,
                    "error": f"Name count ({len(raw_names)}) cannot exceed uploaded files ({len(files)}).",
                    "usn_list": usn_list,
                    "name_list": name_list,
                },
            )

    put_student_files(wizard_id, files)
    if raw_usns:
        set_student_usns(wizard_id, raw_usns)
    if raw_names:
        set_student_names(wizard_id, raw_names)
    state = get_state(wizard_id)
    resp = templates.TemplateResponse(
        request,
        "step_marks.html",
        {"request": request, "wizard_id": wizard_id, "state": state, "error": None},
    )
    resp.set_cookie(WIZARD_COOKIE, wizard_id, httponly=True, samesite="lax")
    return resp


@app.get("/wizard/marks", response_class=HTMLResponse)
async def wizard_marks_get(request: Request) -> HTMLResponse:
    wizard_gc()
    wizard_id = get_or_create_wizard_id(request.cookies.get(WIZARD_COOKIE))
    state = get_state(wizard_id)
    resp = templates.TemplateResponse(
        request,
        "step_marks.html",
        {"request": request, "wizard_id": wizard_id, "state": state, "error": None},
    )
    resp.set_cookie(WIZARD_COOKIE, wizard_id, httponly=True, samesite="lax")
    return resp


@app.post("/wizard/evaluate", response_class=HTMLResponse)
async def wizard_evaluate_post(
    request: Request,
    full_marks: float = Form(10.0),
) -> HTMLResponse:
    wizard_gc()
    wizard_id = get_or_create_wizard_id(request.cookies.get(WIZARD_COOKIE))
    state = get_state(wizard_id)
    if not state or not state.model_path:
        return templates.TemplateResponse(
            request,
            "step_model.html",
            {"request": request, "wizard_id": wizard_id, "state": state, "error": "Please upload the model answer first."},
        )
    if not state.student_paths:
        return templates.TemplateResponse(
            request,
            "step_students.html",
            {"request": request, "wizard_id": wizard_id, "state": state, "error": "Please upload at least one student answer file."},
        )

    set_full_marks(wizard_id, full_marks)
    try:
        results = evaluate_answers_from_paths(
            model_path=state.model_path,
            student_paths=state.student_paths,
            full_marks=full_marks,
            student_usns=state.student_usns,
            student_names=state.student_names,
            wizard_id=wizard_id,
        )
        saved_path = archive_results(results, full_marks)
        resp = templates.TemplateResponse(
            request,
            "results.html",
            {
                "request": request,
                "wizard_id": wizard_id,
                "state": state,
                "results": results,
                "error": None,
                "saved_path": saved_path,
            },
        )
    except Exception as exc:  # noqa: BLE001
        resp = templates.TemplateResponse(
            request,
            "step_marks.html",
            {"request": request, "wizard_id": wizard_id, "state": state, "error": str(exc)},
        )
    resp.set_cookie(WIZARD_COOKIE, wizard_id, httponly=True, samesite="lax")
    return resp


@app.post("/evaluate", response_class=HTMLResponse)
async def evaluate(
    request: Request,
    model_answer: UploadFile = File(...),
    student_answers: list[UploadFile] = File(...),
    full_marks: float = Form(10.0),
) -> HTMLResponse:
    wizard_gc()
    wizard_id = get_or_create_wizard_id(request.cookies.get(WIZARD_COOKIE))
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_model = Path(tmpdir) / model_answer.filename
            tmp_model.write_bytes(await model_answer.read())
            
            tmp_students = []
            for s in student_answers:
                p = Path(tmpdir) / s.filename
                p.write_bytes(await s.read())
                tmp_students.append(str(p))
                
            results = evaluate_answers_from_paths(
                model_path=str(tmp_model),
                student_paths=tmp_students,
                full_marks=full_marks,
                wizard_id=wizard_id,
            )
        resp = templates.TemplateResponse(
            request,
            "index.html",
            {"request": request, "results": results, "error": None},
        )
        resp.set_cookie(WIZARD_COOKIE, wizard_id, httponly=True, samesite="lax")
        return resp
    except Exception as exc:  # noqa: BLE001
        resp = templates.TemplateResponse(
            request,
            "index.html",
            {"request": request, "results": None, "error": str(exc)},
        )
        resp.set_cookie(WIZARD_COOKIE, wizard_id, httponly=True, samesite="lax")
        return resp


@app.get("/wizard/download/summary")
async def wizard_download_summary(request: Request) -> FileResponse:
    wizard_id = request.cookies.get(WIZARD_COOKIE)
    if not wizard_id:
        raise HTTPException(status_code=400, detail="No active session.")
    summary_path = RUNS_DIR / wizard_id / "class_summary.xlsx"
    if not summary_path.exists():
        raise HTTPException(status_code=404, detail="Summary Excel file not found.")
    return FileResponse(
        path=str(summary_path),
        filename="class_summary.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


@app.get("/wizard/download/zip")
async def wizard_download_zip(request: Request) -> FileResponse:
    wizard_id = request.cookies.get(WIZARD_COOKIE)
    if not wizard_id:
        raise HTTPException(status_code=400, detail="No active session.")
    zip_path = RUNS_DIR / wizard_id / "student_evaluations.zip"
    if not zip_path.exists():
        raise HTTPException(status_code=404, detail="Student evaluations ZIP file not found.")
    return FileResponse(
        path=str(zip_path),
        filename="student_evaluations.zip",
        media_type="application/zip"
    )


@app.get("/wizard/download/student/{filename}")
async def wizard_download_student(request: Request, filename: str) -> FileResponse:
    wizard_id = request.cookies.get(WIZARD_COOKIE)
    if not wizard_id:
        raise HTTPException(status_code=400, detail="No active session.")
    filename = os.path.basename(filename)
    student_path = RUNS_DIR / wizard_id / filename
    if not student_path.exists():
        raise HTTPException(status_code=404, detail="Student Excel file not found.")
    return FileResponse(
        path=str(student_path),
        filename=filename,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
