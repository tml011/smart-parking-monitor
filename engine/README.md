# Smart Parking Engine (Rust)

Модуль видеоаналитики: чтение MP4/RTSP через `ffmpeg`, ONNX-инференс (`ort`), IoU-трекинг, проверка ROI-зон и отправка событий/занятости/heartbeat в FastAPI.

## Требования
- Rust (edition 2024)
- `ffmpeg` и `ffprobe` в `PATH`
- Веса модели `rust_dev/best_nms.onnx` и конфиги `rust_dev/inference.yaml`, `rust_dev/model_manifest_latest.json`

## Сборка
```powershell
cd engine
cargo build --release
```

## Быстрый запуск на Windows

Из корня репозитория дважды щёлкнуть `start_engine.bat`: скрипт покажет видео из `docs/demo`, попросит выбрать нужное, сам выставит `ORT_DYLIB_PATH`, проверит модель и сборку и при необходимости поднимет сервер. Варианты: `start_engine.bat fast` — без реального времени, `start_engine.bat demo_parking.mp4` — сразу заданное видео, `start_engine.bat fast new_parking.mp4` — ускоренный прогон заданного видео. Если ONNX Runtime DLL лежит не в `tools/onnxruntime-1.31/...`, задайте `ORT_DYLIB_PATH` вручную.

## Команды запуска (из папки `engine/`)

1. Сверка детектора с эталоном (`cam-01_check_40s.jpg`):
```powershell
cargo run --release -- --check-image ..\docs\demo\cam-01_check_40s.jpg --check-golden ..\ml\reports\ru_parking_check\cam-01_check_40s.json
```

2. Офлайн-прогон видео без бэкенда (только лог в консоль):
```powershell
cargo run --release -- --source ..\docs\demo\demo_parking.mp4 --no-send
```

3. Живая работа с FastAPI (сервер запущен на `http://127.0.0.1:8000`):
```powershell
cargo run --release -- --source ..\docs\demo\demo_parking.mp4 --realtime --server [http://127.0.0.1:8000](http://127.0.0.1:8000)
```

Основные флаги: `--fps` (по умолчанию `5.0`), `--realtime` (темп реального времени для MP4), `--roi` (локальный фолбэк `../roi_config.json`), `--cross-class-iou` (подавление межклассовых дублей, по умолчанию `0.65`).