# Menghentikan GERDGuard: backend Rust (8000) + frontend Next.js (3000)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

# Backend Rust
Get-Process -Name "gerdguard-rust" -ErrorAction SilentlyContinue | Stop-Process -Force
Write-Host "[OK] Backend Rust dihentikan"

# Proses node Next.js (dev server) yang menjalankan frontend ini
Get-CimInstance Win32_Process -Filter "Name = 'node.exe'" |
    Where-Object { $_.CommandLine -like "*next*" -and $_.CommandLine -like "*$root*" } |
    ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
        Write-Host "[OK] Frontend (node pid $($_.ProcessId)) dihentikan"
    }
