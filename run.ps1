# Create the virtual environment if needed, then open Smart Downloader.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "Creating a virtual environment and installing dependencies..."
    py -3 -m venv .venv
    & $python -m pip install --upgrade pip
    & $python -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
}

& $python (Join-Path $PSScriptRoot "main.py")
