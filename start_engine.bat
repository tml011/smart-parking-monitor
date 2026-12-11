@echo off
chcp 65001 >nul
setlocal EnableExtensions
set "ROOT=%~dp0"
cd /d "%ROOT%"

set "SOURCE=%ROOT%docs\demo\new_parking.mp4"
set "REALTIME=--realtime"

:parse
if /i "%~1"=="fast" (
    set "REALTIME="
    shift
    goto parse
)
if not "%~1"=="" (
    set "SOURCE=%~1"
    shift
    goto parse
)
if exist "%SOURCE%" for %%F in ("%SOURCE%") do set "SOURCE=%%~fF"

if not exist "rust_dev\best_nms.onnx" goto :no_model
if not exist "rust_dev\model_manifest_latest.json" goto :no_model
if not exist "%SOURCE%" goto :no_source

where ffmpeg >nul 2>nul
if errorlevel 1 goto :no_ffmpeg

set "ORT_DLL=%ROOT%tools\onnxruntime-1.31\onnxruntime-win-x64-1.31.0\lib\onnxruntime.dll"
if exist "%ORT_DLL%" (
    set "ORT_DYLIB_PATH=%ORT_DLL%"
) else (
    if not defined ORT_DYLIB_PATH goto :no_ort
)

if not exist "engine\target\release\engine.exe" (
    where cargo >nul 2>nul
    if errorlevel 1 goto :no_cargo
    echo Собираю движок: cargo build --release ...
    pushd engine
    cargo build --release
    if errorlevel 1 (
        popd
        goto :build_failed
    )
    popd
)

powershell -NoProfile -Command "try { $null = Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 'http://127.0.0.1:8000/api/v1/state'; exit 0 } catch { exit 1 }"
if errorlevel 1 (
    echo.
    echo Сервер на http://127.0.0.1:8000 не запущен.
    echo Запускаю сервер в отдельном окне ...
    start "Smart Parking Server" cmd /c start.bat server --no-browser
    echo Жду готовности сервера ...
    powershell -NoProfile -Command "$u='http://127.0.0.1:8000/api/v1/state'; for ($i=0; $i -lt 60; $i++) { try { $null = Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 $u; exit 0 } catch { Start-Sleep -Milliseconds 500 } }; exit 1"
    if errorlevel 1 goto :server_failed
)

echo.
echo Движок: %ROOT%engine\target\release\engine.exe
echo Видео:  %SOURCE%
if defined REALTIME (echo Режим:  реальное время) else (echo Режим:  ускоренный)
echo Сервер: http://127.0.0.1:8000
echo.
pushd engine
".\target\release\engine.exe" --source "%SOURCE%" %REALTIME% --server http://127.0.0.1:8000
set "ENGINE_EXIT=%ERRORLEVEL%"
popd
echo.
if not "%ENGINE_EXIT%"=="0" (
    echo Движок завершился с кодом %ENGINE_EXIT%.
) else (
    echo Готово. Журнал: http://127.0.0.1:8000
)
echo.
pause
exit /b %ENGINE_EXIT%

:no_model
echo.
echo Не найдены rust_dev\best_nms.onnx или rust_dev\model_manifest_latest.json.
echo Скачайте их из Release v1.0.0:
echo https://github.com/tml011/smart-parking-monitor/releases/tag/v1.0.0
goto :fail

:no_source
echo.
echo Не найден видеофайл: %SOURCE%
goto :fail

:no_ffmpeg
echo.
echo ffmpeg не найден в PATH. Установите FFmpeg и добавьте его в PATH.
goto :fail

:no_ort
echo.
echo Не найден ONNX Runtime DLL:
echo %ORT_DLL%
echo Укажите путь в переменной ORT_DYLIB_PATH или положите DLL по этому пути.
goto :fail

:no_cargo
echo.
echo Движок не собран, а cargo не найден. Установите Rust:
echo https://rustup.rs/
goto :fail

:build_failed
echo.
echo Сборка движка завершилась с ошибкой.
goto :fail

:server_failed
echo.
echo Сервер не поднялся за 30 секунд. Проверьте его окно.
goto :fail

:fail
echo.
pause
exit /b 1
