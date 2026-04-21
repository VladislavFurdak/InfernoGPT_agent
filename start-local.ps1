# ResearchCore - start all services with LOCAL Ollama

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

# Load .env
if (Test-Path ".env") {
    Get-Content ".env" | ForEach-Object {
        if ($_ -match '^\s*([^#][^=]+)=(.*)$') {
            $key = $matches[1].Trim()
            $val = $matches[2].Trim()
            [Environment]::SetEnvironmentVariable($key, $val, "Process")
        }
    }
}

# Override to local Ollama
$env:RC_LLM_BASE_URL = "http://localhost:11434/v1"
$env:RC_LLM_API_TOKEN = ""
$env:RC_LLM_VERIFY_SSL = "true"

Write-Host "MODE: LOCAL OLLAMA" -ForegroundColor Magenta

# Add Ollama to PATH
$ollamaPath = "$env:LOCALAPPDATA\Programs\Ollama"
if ((Test-Path $ollamaPath) -and ($env:PATH -notlike "*Ollama*")) {
    $env:PATH = "$env:PATH;$ollamaPath"
}

# Start Ollama if not running
try { Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 3 | Out-Null }
catch {
    Write-Host "Starting Ollama..." -ForegroundColor Cyan
    Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep 5
}
Write-Host "[OK] Ollama (local)" -ForegroundColor Green

# Verify Serper API key
if (-not $env:RC_SERPER_API_KEY) {
    Write-Host "[WARN] RC_SERPER_API_KEY not set — web_search will fail." -ForegroundColor Yellow
} else {
    Write-Host "[OK] Serper API key present" -ForegroundColor Green
}

# Verify Zyte API key
if (-not $env:RC_ZYTE_API_KEY) {
    Write-Host "[WARN] RC_ZYTE_API_KEY not set — web_fetch/pdf_read will fail." -ForegroundColor Yellow
} else {
    Write-Host "[OK] Zyte API key present" -ForegroundColor Green
}

# Start Kroki (diagram generation) if not running
try { Invoke-RestMethod -Uri "http://localhost:8000/health" -TimeoutSec 3 | Out-Null }
catch {
    Write-Host "Starting Kroki..." -ForegroundColor Cyan
    docker start kroki 2>$null
    if ($LASTEXITCODE -ne 0) {
        docker run -d --name kroki -p 8000:8000 yuzutech/kroki 2>$null
    }
    Start-Sleep 3
}
Write-Host "[OK] Kroki (diagrams)" -ForegroundColor Green

# Create data dir if missing
if (-not (Test-Path "data")) { New-Item -ItemType Directory -Path "data" | Out-Null }

# Start API server
Write-Host ""
Write-Host "All services ready. Starting API on port 8080..." -ForegroundColor Green
Write-Host "Progress will show as [ResearchCore] lines below." -ForegroundColor Yellow
Write-Host "Press Ctrl+C to stop." -ForegroundColor Yellow
Write-Host ""

python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8080 --reload
