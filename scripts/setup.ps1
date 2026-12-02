# Setup otomatis MACA-PHF untuk Windows (PowerShell)
# Pemakaian:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 [-Optional]
param([switch]$Optional)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Test-Py($exe, $extra) {
    try { & $exe @extra -c "import sys; exit(0 if sys.version_info >= (3,10) else 1)" *> $null; return $LASTEXITCODE -eq 0 } catch { return $false }
}
$pyExe = $null; $pyArgs = @()
if (Test-Py "py" @("-3")) { $pyExe = "py"; $pyArgs = @("-3") }
elseif (Test-Py "python" @()) { $pyExe = "python" }
if (-not $pyExe) { Write-Error "Python 3.10+ tidak ditemukan. Install dari https://www.python.org/downloads/ (centang 'Add python.exe to PATH')." }
Write-Host ">> Memakai: $pyExe $pyArgs"

if (-not (Test-Path ".venv")) {
    Write-Host ">> Membuat virtual environment .venv"
    & $pyExe @pyArgs -m venv .venv
}
$vpy = ".\.venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip

Write-Host ">> Install PyTorch (CPU). Untuk GPU NVIDIA lihat https://pytorch.org/get-started/locally/"
& $vpy -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $vpy -m pip install -r requirements.txt
if ($Optional) { & $vpy -m pip install -r requirements-optional.txt }
& $vpy -m pip install -e . --no-deps

Write-Host ""
& .\.venv\Scripts\maca.exe check
Write-Host ""
Write-Host "Selesai! Aktifkan environment:  .\.venv\Scripts\Activate.ps1"
Write-Host "Lalu coba:                      maca quickstart"
