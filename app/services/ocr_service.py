from __future__ import annotations

import io
import json
import os
import tempfile
from pathlib import Path

import pytesseract
from fastapi import UploadFile
from pdf2image import convert_from_path
from google.cloud import vision
from PIL import Image, ImageFilter, ImageOps
import fitz  # PyMuPDF

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".pdf"}
OCR_PROVIDER = os.getenv("OCR_PROVIDER", "google").strip().lower()
GOOGLE_OCR_TIMEOUT_SECONDS = float(os.getenv("GOOGLE_OCR_TIMEOUT_SECONDS", "8"))
PDF_RENDER_SCALE = float(os.getenv("PDF_RENDER_SCALE", "2.0"))


def _configure_tesseract_binary() -> None:
    # Auto-configure common Windows install path when PATH is not refreshed.
    if os.name != "nt":
        return
    windows_tesseract = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if windows_tesseract.exists():
        pytesseract.pytesseract.tesseract_cmd = str(windows_tesseract)


_configure_tesseract_binary()


def _validate_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format: {filename}. Use JPG, PNG, or PDF."
        )
    return ext


async def extract_text_from_upload(file: UploadFile) -> str:
    ext = _validate_extension(file.filename or "")
    content = await file.read()
    if not content:
        return ""

    if ext == ".pdf":
        return _extract_text_from_pdf_bytes(content)

    if OCR_PROVIDER == "google":
        google_text = _extract_text_with_google_vision(content)
        if google_text.strip():
            return google_text

    return _extract_text_from_image_bytes(content)


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    ext = _validate_extension(filename or "")
    if not content:
        return ""

    if ext == ".pdf":
        return _extract_text_from_pdf_bytes(content)

    if OCR_PROVIDER == "google":
        google_text = _extract_text_with_google_vision(content)
        if google_text.strip():
            return google_text

    return _extract_text_from_image_bytes(content)


def _extract_text_from_image_bytes(content: bytes) -> str:
    image = Image.open(io.BytesIO(content))
    return _extract_text_from_image(image, fast_mode=False)


def _extract_text_from_image(image: Image.Image, fast_mode: bool = False) -> str:
    prepared_images = _prepare_image_variants(image, fast_mode=fast_mode)
    return _run_ocr_variants(prepared_images, fast_mode=fast_mode)


def _extract_text_with_google_vision(content: bytes) -> str:
    if not _can_use_google_vision():
        return ""
    try:
        client = vision.ImageAnnotatorClient()
        image = vision.Image(content=content)
        response = client.document_text_detection(
            image=image,
            retry=None,
            timeout=GOOGLE_OCR_TIMEOUT_SECONDS,
        )
        if response.error.message:
            return ""
        if response.full_text_annotation and response.full_text_annotation.text:
            return response.full_text_annotation.text
        if response.text_annotations:
            return response.text_annotations[0].description
        return ""
    except Exception:  # noqa: BLE001
        # Fall back to Tesseract when Vision credentials/config are unavailable.
        return ""


def _can_use_google_vision() -> bool:
    creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if not creds_path:
        return False

    path = Path(creds_path)
    if not path.exists() or path.suffix.lower() != ".json":
        return False

    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload.get("type") == "service_account" and bool(payload.get("client_email"))
    except Exception:  # noqa: BLE001
        return False


def _prepare_image_variants(image: Image.Image, fast_mode: bool = False) -> list[Image.Image]:
    base = ImageOps.exif_transpose(image).convert("L")
    # Improve OCR on mobile photos of handwritten pages.
    scale_factor = 1 if fast_mode else 2
    enlarged = base.resize(
        (max(1, int(base.width * scale_factor)), max(1, int(base.height * scale_factor))),
        Image.Resampling.LANCZOS,
    )
    denoised = enlarged.filter(ImageFilter.MedianFilter(size=3))
    sharpened = denoised.filter(ImageFilter.SHARPEN)
    high_contrast = ImageOps.autocontrast(sharpened)

    if fast_mode:
        return [high_contrast]

    binary = high_contrast.point(lambda p: 255 if p > 160 else 0, mode="1").convert("L")
    soft_binary = high_contrast.point(lambda p: 255 if p > 135 else 0, mode="1").convert("L")
    return [high_contrast, binary, soft_binary]


def _run_ocr_variants(images: list[Image.Image], fast_mode: bool = False) -> str:
    configs = ["--oem 3 --psm 6"] if fast_mode else [
        "--oem 3 --psm 6",
        "--oem 3 --psm 3",
        "--oem 3 --psm 1",
    ]
    candidates: list[str] = []
    for img in images:
        for config in configs:
            text = pytesseract.image_to_string(img, config=config)
            cleaned = " ".join(text.split())
            if cleaned:
                candidates.append(text)

    if not candidates:
        return ""

    # Pick candidate with most useful characters.
    return max(candidates, key=lambda t: sum(ch.isalnum() for ch in t))


def _extract_text_from_pdf_bytes(content: bytes) -> str:
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        try:
            pages = convert_from_path(tmp_path)
        except Exception:  # noqa: BLE001
            # `pdf2image` requires Poppler on Windows; fall back to PyMuPDF rendering.
            pages = _render_pdf_pages_with_pymupdf(content)
        text_blocks: list[str] = []
        for page in pages:
            text_blocks.append(_extract_text_from_image(page, fast_mode=True))
        return "\n".join(text_blocks)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _render_pdf_pages_with_pymupdf(content: bytes) -> list[Image.Image]:
    doc = fitz.open(stream=content, filetype="pdf")
    pages: list[Image.Image] = []
    try:
        for i in range(doc.page_count):
            page = doc.load_page(i)
            # Keep PDF rendering lighter for faster OCR; configurable by env var.
            mat = fitz.Matrix(PDF_RENDER_SCALE, PDF_RENDER_SCALE)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            pages.append(img)
        return pages
    finally:
        doc.close()
