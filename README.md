# Student Descriptive Answer Evaluation System

Web app to evaluate descriptive student answers using OCR + semantic similarity.

## Features

- Teacher uploads:
  - Model answer key image/PDF
  - Multiple student answer images/PDFs
- OCR extraction with Google Vision (primary) + Tesseract fallback
- Text cleaning (lowercase, special-char cleanup, spacing)
- Semantic similarity with Sentence-BERT embeddings
- Cosine similarity based comparison
- Rule-based partial mark assignment

## Tech Stack

- FastAPI
- Jinja2 templates (server-rendered UI)
- Google Vision OCR + Tesseract + pdf2image
- sentence-transformers
- scikit-learn

## Setup

1. Install Python 3.10+
2. Install Tesseract OCR on your system and add to PATH
3. Install Poppler (required by `pdf2image`) and add to PATH
4. (Recommended for handwriting) Enable Google Vision OCR:
   - Create a Google Cloud project and enable Vision API
   - Create a service account key JSON file
   - Set env variable in PowerShell:

```powershell
$env:GOOGLE_APPLICATION_CREDENTIALS="C:\path\to\your-google-key.json"
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

Optional provider override (default is `google` with fallback to Tesseract):

```powershell
$env:OCR_PROVIDER="google"
```

## Run

```bash
uvicorn app.main:app --reload
```

Open: <http://127.0.0.1:8001>

## Marking Bands

- `0.90 - 1.00`: Full marks
- `0.70 - 0.89`: High partial marks
- `0.50 - 0.69`: Medium partial marks
- `0.30 - 0.49`: Low marks
- `< 0.30`: Very low / zero

## Notes

- This is meaning-based scoring using sentence embeddings.
- If Google Vision credentials are not set, the app automatically falls back to Tesseract.
## Quick Run

### Option 1: Double click or run `run.bat` / `run.ps1`
```bash
run.bat
```

### Option 2: Run directly via Python / Uvicorn
```bash
python -m uvicorn app.main:app --reload --port 8001
```

Open in browser: <http://127.0.0.1:8001>

```bash
The server is up and running.

Port 8001 is listening, and startup finished successfully after the model loaded. You can open the app at http://127.0.0.1:8001.

To run it yourself next time:

```powershell
cd C:\Users\nihak\OneDrive\Desktop\Answer_Evaluation\automated-answer-script-evaluation
& C:\Users\nihak\OneDrive\Desktop\Answer_Evaluation\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --reload --port 8001
```