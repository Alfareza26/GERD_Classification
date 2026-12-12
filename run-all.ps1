# GerDGuard launcher: Rust backend (8000) + Python baseline (8001, optional) + Next.js frontend (3000)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$logs = Join-Path $env:TEMP "opencode"
New-Item -ItemType Directory -Force $logs | Out-Null

function Test-Port($port) {
    return [bool](Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
}

# ---- 1. Rust backend on 8000 ----
if (Test-Port 8000) {
    Write-Host "[OK] Backend Rust sudah berjalan di port 8000"
} else {
    $exe = Join-Path $root "backend-rust\target\release\gerdguard-rust.exe"
    if (-not (Test-Path $exe)) {
        Write-Host "[..] Binary belum ada, build release dulu..."
        Push-Location (Join-Path $root "backend-rust")
        cargo build --release
        Pop-Location
    }
    Start-Process -WindowStyle Hidden -FilePath $exe `
        -WorkingDirectory (Join-Path $root "backend-rust") `
        -RedirectStandardOutput (Join-Path $logs "server.log") `
        -RedirectStandardError (Join-Path $logs "server-err.log")
    Write-Host "[OK] Backend Rust dimulai di port 8000"
}

# ---- 2. Frontend Next.js on 3000 ----
if (Test-Port 3000) {
    Write-Host "[OK] Frontend sudah berjalan di port 3000"
} else {
    $frontend = Join-Path $root "frontend"
    Start-Process -WindowStyle Hidden -FilePath "cmd.exe" `
        -ArgumentList "/c npm run dev" `
        -WorkingDirectory $frontend `
        -RedirectStandardOutput (Join-Path $logs "frontend.log") `
        -RedirectStandardError (Join-Path $logs "frontend-err.log")
    Write-Host "[OK] Frontend Next.js dimulai di port 3000"
}

# ---- 3. Tunggu sampai siap ----
$deadline = (Get-Date).AddSeconds(90)
while ((Get-Date) -lt $deadline) {
    $backendOk = $false; $frontOk = $false
    try { $backendOk = ((Invoke-WebRequest -Uri "http://127.0.0.1:8000/health" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200) } catch {}
    try { $frontOk = ((Invoke-WebRequest -Uri "http://127.0.0.1:3000" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200) } catch {}
    if ($backendOk -and $frontOk) { break }
    Start-Sleep -Seconds 2
}

try {
    $h = Invoke-WebRequest -Uri "http://127.0.0.1:8000/health" -UseBasicParsing -TimeoutSec 3
    Write-Host "[OK] Backend health: $($h.Content)"
} catch { Write-Host "[GAGAL] Backend tidak merespon di http://127.0.0.1:8000/health" }

try {
    $f = Invoke-WebRequest -Uri "http://127.0.0.1:3000" -UseBasicParsing -TimeoutSec 3
    Write-Host "[OK] Frontend merespon di http://localhost:3000 (status $($f.StatusCode))"
    Write-Host ""
    Write-Host "Buka di browser: http://localhost:3000"
} catch { Write-Host "[GAGAL] Frontend tidak merespon di http://localhost:3000" }
