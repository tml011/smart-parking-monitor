# Проверка окружения и установка зависимостей для ML.
# Запуск из корня проекта:
#   powershell -ExecutionPolicy Bypass -File ml\setup.ps1

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

Write-Host "Project root: $projectRoot"

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    Write-Host "py launcher не найден. Установи Python 3.12:"
    Write-Host "  winget install -e --id Python.Python.3.12"
    exit 1
}

$versions = & py -0p 2>&1
Write-Host $versions

cmd /c "py -3.12 --version >nul 2>&1"
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Python 3.12 не найден. Сейчас доступен только другой Python."
    Write-Host "Установи 3.12 и повтори:"
    Write-Host "  winget install -e --id Python.Python.3.12"
    exit 1
}

$venv = Join-Path $projectRoot ".venv"
if (-not (Test-Path $venv)) {
    Write-Host "Создаю venv на Python 3.12..."
    & py -3.12 -m venv $venv
}

$python = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Не найден $python"
}

Write-Host "Устанавливаю PyTorch cu128..."
& $python -m pip install --upgrade pip
& $python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

Write-Host "Устанавливаю остальные зависимости..."
& $python -m pip install -r (Join-Path $projectRoot "ml\requirements.txt")

Write-Host "Проверка CUDA:"
& $python -c "import torch; print('torch', torch.__version__); print('cuda_available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

Write-Host ""
Write-Host "Готово. Активация: .\.venv\Scripts\Activate.ps1"
