# Run this on the COMPUTE LAPTOP (RTX 5050 8GB + 24GB RAM)
$ErrorActionPreference = "Stop"

Write-Host "1. Installing Compute Laptop Python dependencies..." -ForegroundColor Cyan
python -m pip install -r requirements.txt

Write-Host "2. Downloading natural offline voice (Kokoro-82M)..." -ForegroundColor Cyan
python scripts/download_kokoro.py

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example — edit GAME_HOST to your Game Laptop's Wi-Fi IP!" -ForegroundColor Yellow
}

if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "3. Ollama not found in PATH. Installing via winget..." -ForegroundColor Yellow
    winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements
}

Write-Host "4. Pulling Vision-Language Model (qwen2.5vl:7b fits in 8GB VRAM)..." -ForegroundColor Cyan
ollama pull qwen2.5vl:7b

Write-Host "`nSetup complete! Update GAME_HOST in .env and run: python -m compute_brain.main" -ForegroundColor Green
