$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$VenvPython = Join-Path $Root "..\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    $VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
}
if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv (Join-Path $Root "..\.venv")
    $VenvPython = Join-Path $Root "..\.venv\Scripts\python.exe"
}

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  Student Descriptive Answer Evaluation System" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "Checking Python dependencies..." -ForegroundColor Yellow
$ReqFile = Join-Path $Root "requirements.txt"
$ReqStamp = Join-Path $Root ".deps.stamp"
$NeedsInstall = $true
if ((Test-Path $ReqStamp) -and (Test-Path $ReqFile)) {
    $StampTime = (Get-Item $ReqStamp).LastWriteTimeUtc
    $ReqTime = (Get-Item $ReqFile).LastWriteTimeUtc
    if ($StampTime -ge $ReqTime) {
        $NeedsInstall = $false
    }
}
if ($NeedsInstall) {
    & $VenvPython -m pip install -q -r requirements.txt python-dotenv
    Set-Content -Path $ReqStamp -Value (Get-Date -Format o)
} else {
    Write-Host "Dependencies up to date." -ForegroundColor Green
}

$Tesseract = "C:\Program Files\Tesseract-OCR\tesseract.exe"
if (-not (Test-Path $Tesseract)) {
    Write-Host "Tesseract OCR not found. Install it for best handwriting OCR:" -ForegroundColor Yellow
    Write-Host "  winget install --id UB-Mannheim.TesseractOCR -e" -ForegroundColor Gray
} else {
    Write-Host "Tesseract OCR: OK" -ForegroundColor Green
}

$Port = if ($env:PORT) { $env:PORT } else { "8001" }
$HostName = if ($env:HOST) { $env:HOST } else { "127.0.0.1" }
$Url = "http://${HostName}:$Port"

Write-Host ""
Write-Host "Starting server at $Url" -ForegroundColor Yellow
Write-Host "Press Ctrl+C to stop." -ForegroundColor Gray
Write-Host ""

Start-Process $Url
& $VenvPython -m uvicorn app.main:app --port $Port --host $HostName
