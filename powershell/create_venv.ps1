param(
    [string]$PythonVersion = "3.11"
)

$ErrorActionPreference = "Stop"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is not installed or not on PATH. Install uv before running this script."
}

$projectDir = Split-Path -Parent $PSScriptRoot
Push-Location $projectDir
try {
    if (Test-Path -LiteralPath ".venv") {
        throw ".venv already exists. Activate it or rename it before creating a new environment."
    }

    & uv venv --python $PythonVersion .venv
    if ($LASTEXITCODE -ne 0) {
        throw "uv failed to create .venv with exit code $LASTEXITCODE."
    }

    $python = Join-Path $projectDir ".venv\Scripts\python.exe"
    & uv pip install --python $python --torch-backend auto --editable .
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency installation failed with exit code $LASTEXITCODE. Retry with uv pip install --python .venv\Scripts\python.exe --torch-backend auto --editable ."
    }

    & $python -c "import sys, torch; available = torch.cuda.is_available(); print('PyTorch:', torch.__version__, '; CUDA:', torch.version.cuda, '; GPU available:', available); sys.exit(0 if available else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw "The environment was created, but CUDA verification failed. Check the NVIDIA driver and PyTorch installation."
    }

    Write-Host "Environment ready. Activate it with: & '$projectDir\.venv\Scripts\Activate.ps1'"
}
finally {
    Pop-Location
}
