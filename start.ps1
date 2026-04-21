# ResearchCore - start all services and API server
# Uses remote GPU server via SSH tunnel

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

# --- Remote server config (from .env — never hardcode) ---
$SSH_HOST = $env:RC_GPU_SSH_HOST
$SSH_PORT = if ($env:RC_GPU_SSH_PORT) { [int]$env:RC_GPU_SSH_PORT } else { 22 }
$SSH_KEY  = if ($env:RC_GPU_SSH_KEY) { $env:RC_GPU_SSH_KEY } else { "$env:USERPROFILE\.ssh\id_ed25519" }
$TUNNEL_LOCAL_PORT = if ($env:RC_GPU_TUNNEL_LOCAL_PORT) { [int]$env:RC_GPU_TUNNEL_LOCAL_PORT } else { 11435 }
$TUNNEL_REMOTE_PORT = if ($env:RC_GPU_TUNNEL_REMOTE_PORT) { [int]$env:RC_GPU_TUNNEL_REMOTE_PORT } else { 8080 }

if (-not $SSH_HOST) {
    Write-Host "[ERROR] RC_GPU_SSH_HOST not set. Put it in .env." -ForegroundColor Red
    exit 1
}

Write-Host "MODE: REMOTE GPU SERVER ($SSH_HOST)" -ForegroundColor Magenta

# Kill any existing tunnel on this port
$existing = Get-NetTCPConnection -LocalPort $TUNNEL_LOCAL_PORT -ErrorAction SilentlyContinue
if ($existing) {
    $existing | ForEach-Object {
        Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep 1
}

# Start SSH tunnel in background
Write-Host "Opening SSH tunnel (localhost:$TUNNEL_LOCAL_PORT -> server:$TUNNEL_REMOTE_PORT)..." -ForegroundColor Cyan
$tunnelProc = Start-Process ssh -ArgumentList @(
    "-p", $SSH_PORT,
    "-i", $SSH_KEY,
    "-o", "StrictHostKeyChecking=no",
    "-o", "ServerAliveInterval=30",
    "-o", "ServerAliveCountMax=3",
    "-N",
    "-L", "${TUNNEL_LOCAL_PORT}:localhost:${TUNNEL_REMOTE_PORT}",
    "root@$SSH_HOST"
) -WindowStyle Hidden -PassThru
Start-Sleep 3

# Verify tunnel
try {
    $resp = Invoke-RestMethod -Uri "https://localhost:$TUNNEL_LOCAL_PORT/api/tags" `
        -Headers @{ Authorization = "Bearer $env:RC_LLM_API_TOKEN" } `
        -SkipCertificateCheck -TimeoutSec 10
    $modelNames = ($resp.models | ForEach-Object { $_.name }) -join ", "
    Write-Host "[OK] Remote Ollama via tunnel (models: $modelNames)" -ForegroundColor Green
} catch {
    Write-Host "[WARN] Tunnel connected but Ollama not responding. Check server." -ForegroundColor Yellow
}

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
