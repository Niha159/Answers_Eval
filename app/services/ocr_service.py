from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import base64
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from dotenv import load_dotenv

# Ensure environment variables are loaded
load_dotenv()

import pytesseract
from fastapi import UploadFile
from pdf2image import convert_from_path
from google.cloud import vision
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import fitz  # PyMuPDF

from app.services.db_service import get_cached_ocr, save_cached_ocr

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".pdf"}
OCR_PROVIDER = os.getenv("OCR_PROVIDER", "google").strip().lower()
GOOGLE_OCR_TIMEOUT_SECONDS = float(os.getenv("GOOGLE_OCR_TIMEOUT_SECONDS", "8"))
PDF_RENDER_SCALE = float(os.getenv("PDF_RENDER_SCALE", "1.5"))
GEMINI_OCR_MAX_DIMENSION = int(os.getenv("GEMINI_OCR_MAX_DIMENSION", "1400"))
GEMINI_OCR_TIMEOUT_SECONDS = float(os.getenv("GEMINI_OCR_TIMEOUT_SECONDS", "45"))
GEMINI_PDF_MAX_BYTES = int(os.getenv("GEMINI_PDF_MAX_BYTES", "1200000"))
OCR_MAX_WORKERS = max(1, int(os.getenv("OCR_MAX_WORKERS", "3")))
OCR_MAX_PDF_PAGES = max(1, int(os.getenv("OCR_MAX_PDF_PAGES", "20")))
_ocr_cache: dict[str, str] = {}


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


def _compress_image_for_gemini(content: bytes) -> tuple[bytes, str]:
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(content))).convert("RGB")
        if max(image.size) > GEMINI_OCR_MAX_DIMENSION:
            image.thumbnail(
                (GEMINI_OCR_MAX_DIMENSION, GEMINI_OCR_MAX_DIMENSION),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=85, optimize=True)
        return buf.getvalue(), "image/jpeg"
    except Exception:
        mime_type = "image/jpeg"
        if content.startswith(b"\x89PNG\r\n\x1a\n"):
            mime_type = "image/png"
        return content, mime_type


def _prepare_gemini_payload(content: bytes) -> tuple[bytes, str]:
    if content.startswith(b"%PDF"):
        if len(content) > GEMINI_PDF_MAX_BYTES:
            return b"", ""
        return content, "application/pdf"
    return _compress_image_for_gemini(content)


def _extract_text_with_gemini(content: bytes) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return ""

    prepared_content, mime_type = _prepare_gemini_payload(content)
    if not prepared_content:
        return ""

    preferred_model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()
    models_to_try = list(
        dict.fromkeys([preferred_model, "gemini-3.1-flash-lite", "gemini-flash-lite-latest"])
    )

    base64_data = base64.b64encode(prepared_content).decode("utf-8")
    
    prompt = (
        "You are an expert OCR system. Transcribe the text from this student answer sheet image. "
        "Format each answer using exam sub-question IDs like [Q1a], [Q1b], [Q2a], [Q2b], ... [Q10a], [Q10b]. "
        "For example, an answer for question 1 part (a) must start with '[Q1a]'. "
        "Keep all text, question numbers, and answers intact. "
        "Output ONLY the formatted transcribed text. Do not add any introduction, greeting, markdown formatting wrapper, or conversational filler."
    )
    
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inlineData": {
                            "mimeType": mime_type,
                            "data": base64_data
                        }
                    }
                ]
            }
        ]
    }
    
    headers = {"Content-Type": "application/json"}

    for model in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        try:
            print(f"[OCR] Trying Gemini model {model} ({len(prepared_content) // 1024} KB)...")
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=(15, GEMINI_OCR_TIMEOUT_SECONDS),
            )
            if response.status_code != 200:
                print(f"Gemini API model {model} returned HTTP {response.status_code}: {response.text[:150]}")
                if response.status_code in {404, 429}:
                    continue
                break
            res_json = response.json()
            candidates = res_json.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    extracted = parts[0].get("text", "")
                    if extracted.strip():
                        print(f"[OCR] Gemini model {model} succeeded.")
                        return extracted
        except (requests.Timeout, TimeoutError, requests.exceptions.ConnectionError) as e:
            print(f"Gemini OCR timeout/network error with model {model}: {e}")
            break
        except Exception as e:
            print(f"Gemini OCR error with model {model}: {e}")
            continue

    return ""


async def extract_text_from_upload(file: UploadFile) -> str:
    ext = _validate_extension(file.filename or "")
    content = await file.read()
    if not content:
        return ""

    if ext == ".pdf":
        return _extract_text_from_pdf_bytes(content)

    # 1. Try Gemini OCR if key is set
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        gemini_text = _extract_text_with_gemini(content)
        if gemini_text.strip():
            return gemini_text

    # 2. Try Google Vision OCR
    if OCR_PROVIDER == "google":
        google_text = _extract_text_with_google_vision(content)
        if google_text.strip():
            return google_text

    # 3. Fallback to Tesseract
    return _extract_text_from_image_bytes(content)


def _cache_key(filename: str, content: bytes) -> str:
    digest = hashlib.sha256(content).hexdigest()
    return f"{Path(filename or 'file').suffix.lower()}:{digest}"


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    ext = _validate_extension(filename or "")
    if not content:
        return ""

    cache_key = _cache_key(filename, content)
    # 1. Memory cache check
    cached = _ocr_cache.get(cache_key)
    if cached is not None:
        print(f"[OCR] Memory cache hit for {filename}")
        return cached

    # 2. SQLite DB cache check
    content_hash = hashlib.sha256(content).hexdigest()
    db_cached = get_cached_ocr(content_hash)
    if db_cached is not None:
        print(f"[OCR] DB cache hit for {filename}")
        _ocr_cache[cache_key] = db_cached
        return db_cached

    # 3. OCR extraction
    if ext == ".pdf":
        text = _extract_text_from_pdf_bytes(content)
    else:
        text = _extract_text_from_image_file(content)

    _ocr_cache[cache_key] = text
    save_cached_ocr(content_hash, filename, text)
    return text


def extract_text_from_paths_parallel(
    files: list[tuple[str, bytes]],
) -> dict[str, str]:
    """OCR multiple files concurrently. Returns {filename: text}."""
    if not files:
        return {}

    if len(files) == 1:
        name, content = files[0]
        return {name: extract_text_from_bytes(name, content)}

    results: dict[str, str] = {}
    workers = min(OCR_MAX_WORKERS, len(files))
    print(f"[OCR] Processing {len(files)} file(s) with up to {workers} workers...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(extract_text_from_bytes, name, content): name
            for name, content in files
        }
        for future in as_completed(future_map):
            name = future_map[future]
            try:
                results[name] = future.result()
            except Exception as exc:  # noqa: BLE001
                print(f"[OCR] Failed for {name}: {exc}")
                results[name] = ""
    return results


def _extract_text_from_image_file(content: bytes) -> str:
    # 1. Try Gemini OCR if key is set
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        gemini_text = _extract_text_with_gemini(content)
        if gemini_text.strip():
            return gemini_text

    # 2. Try Google Vision OCR
    if OCR_PROVIDER == "google":
        google_text = _extract_text_with_google_vision(content)
        if google_text.strip():
            return google_text

    # 3. Fallback to Tesseract
    return _extract_text_from_image_bytes(content)


def _image_to_gemini_bytes(image: Image.Image) -> bytes:
    img = ImageOps.exif_transpose(image).convert("RGB")
    if max(img.size) > GEMINI_OCR_MAX_DIMENSION:
        img = img.copy()
        img.thumbnail(
            (GEMINI_OCR_MAX_DIMENSION, GEMINI_OCR_MAX_DIMENSION),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85, optimize=True)
    return buf.getvalue()


def _ocr_pdf_page(page: Image.Image, use_gemini: bool) -> str:
    if use_gemini:
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        if gemini_key:
            gemini_text = _extract_text_with_gemini(_image_to_gemini_bytes(page))
            if gemini_text.strip():
                return gemini_text
    return _extract_text_from_image(page, fast_mode=True, skip_gemini=True)


def _ocr_pdf_pages(content: bytes, use_gemini: bool = True) -> str:
    pages = _render_pdf_pages_with_pymupdf(content)
    if not pages:
        return ""

    pages = pages[:OCR_MAX_PDF_PAGES]
    mode = "Gemini" if use_gemini else "Tesseract"
    print(f"[OCR] {mode} OCR on {len(pages)} PDF page(s)...")

    text_blocks: list[str] = [""] * len(pages)
    if len(pages) == 1:
        text_blocks[0] = _ocr_pdf_page(pages[0], use_gemini=use_gemini)
    else:
        workers = min(OCR_MAX_WORKERS, len(pages))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {
                pool.submit(_ocr_pdf_page, page, use_gemini): index
                for index, page in enumerate(pages)
            }
            for future in as_completed(future_map):
                index = future_map[future]
                try:
                    text_blocks[index] = future.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"[OCR] PDF page {index + 1} failed: {exc}")
    return "\n".join(block for block in text_blocks if block.strip())


def _extract_text_from_image_bytes(content: bytes) -> str:
    image = Image.open(io.BytesIO(content))
    return _extract_text_from_image(image, fast_mode=False)


def _extract_text_from_image(
    image: Image.Image, fast_mode: bool = False, skip_gemini: bool = False
) -> str:
    if not skip_gemini:
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        if gemini_key:
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format="JPEG", quality=85, optimize=True)
            gemini_text = _extract_text_with_gemini(img_byte_arr.getvalue())
            if gemini_text.strip():
                return gemini_text

        if OCR_PROVIDER == "google" and _can_use_google_vision():
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format="JPEG", quality=85, optimize=True)
            google_text = _extract_text_with_google_vision(img_byte_arr.getvalue())
            if google_text.strip():
                return google_text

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


def _preprocess_image_for_ocr(image: Image.Image) -> Image.Image:
    """
    Applies image preprocessing before OCR:
    - Orientation correction via EXIF
    - Grayscale conversion & contrast normalization
    - Sharpness enhancement for handwritten strokes
    - Noise filtering
    """
    img = ImageOps.exif_transpose(image).convert("L")
    # Autocontrast & brightness normalization
    img = ImageOps.autocontrast(img, cutoff=1)
    
    # Enhance sharpness for handwritten strokes
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(1.8)

    # Contrast boost
    contrast_enhancer = ImageEnhance.Contrast(img)
    img = contrast_enhancer.enhance(1.4)
    
    return img


def _prepare_image_variants(image: Image.Image, fast_mode: bool = False) -> list[Image.Image]:
    base = _preprocess_image_for_ocr(image)
    scale_factor = 1.0 if fast_mode else 1.5
    enlarged = base.resize(
        (max(1, int(base.width * scale_factor)), max(1, int(base.height * scale_factor))),
        Image.Resampling.LANCZOS,
    )
    high_contrast = ImageOps.autocontrast(enlarged)

    if fast_mode:
        return [high_contrast]

    binary = high_contrast.point(lambda p: 255 if p > 150 else 0, mode="1").convert("L")
    return [high_contrast, binary]


def _run_ocr_variants(images: list[Image.Image], fast_mode: bool = False) -> str:
    configs = ["--oem 3 --psm 6"] if fast_mode else [
        "--oem 3 --psm 6",
        "--oem 3 --psm 3",
    ]
    candidates: list[str] = []
    for img in images:
        for config in configs:
            try:
                text = pytesseract.image_to_string(img, config=config)
                cleaned = " ".join(text.split())
                if cleaned:
                    candidates.append(text)
            except Exception as e:
                print(f"Tesseract OCR notice (binary not installed or failed): {e}")
                return ""

    if not candidates:
        return ""

    # Pick candidate with most useful characters.
    return max(candidates, key=lambda t: sum(ch.isalnum() for ch in t))


def _extract_text_from_pdf_bytes(content: bytes) -> str:
    # 1. Try direct text extraction with PyMuPDF first (for digital PDFs)
    try:
        doc = fitz.open(stream=content, filetype="pdf")
        direct_text_blocks = []
        for page in doc:
            t = page.get_text()
            if t.strip():
                direct_text_blocks.append(t)
        doc.close()
        direct_full_text = "\n".join(direct_text_blocks).strip()
        if len(direct_full_text) > 30:
            return direct_full_text
    except Exception:
        pass

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        # 2a. Small scanned PDF — send whole file to Gemini
        if len(content) <= GEMINI_PDF_MAX_BYTES:
            gemini_text = _extract_text_with_gemini(content)
            if gemini_text.strip():
                return gemini_text
        # 2b. Large scanned PDF — Gemini OCR page-by-page (handwriting)
        page_text = _ocr_pdf_pages(content, use_gemini=True)
        if page_text.strip():
            return page_text

    # 3. Final fallback: Tesseract page-by-page
    return _ocr_pdf_pages(content, use_gemini=False)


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
