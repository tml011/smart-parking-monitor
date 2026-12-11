# Smart Parking Monitor

Прототип системы мониторинга парковочного пространства и фиксации нарушений по видео со стационарных камер.

## Стек

- **ML:** Python 3.12, PyTorch 2.11 + CUDA 12.8, Ultralytics YOLO11s, ONNX Runtime.
- **Движок:** Rust, ONNX Runtime (`ort`), FFmpeg/`ffmpeg-sidecar`, трекинг, зоны, таймеры нарушений.
- **Бэкенд:** FastAPI, SQLite, WebSocket, HTML5/JS-дашборд.
- **Разметка зон:** `roi_config.json`, редактор полигонов.

## Структура

```text
ml/            подготовка данных, обучение, экспорт ONNX, golden-тесты
rust_dev/      готовый пакет для Rust: ONNX, manifest, golden, контракт
start.bat      быстрый запуск на Windows
start.py       создание окружения и запуск сервера
start_engine.bat  запуск Rust-движка на видео
docs/          план проекта и распределение ролей
data/          датасет (не хранится в Git)
```

## Быстрый запуск

Для Windows достаточно дважды щёлкнуть `start.bat` в корне репозитория. При первом запуске скрипт сам создаст `.venv-web`, установит зависимости и предложит режим:

1. **Демонстрация** — сервер, синтетические зоны, события и видео `docs/demo/new_parking.mp4`; Rust-движок не нужен.
2. **Сервер** — чистый бэкенд для подключения Rust-движка.
3. **Тест Rust-движка** — выбор видео из `docs/demo` и запуск реального движка; сервер поднимается автоматически.

После запуска откроется <http://127.0.0.1:8000>. Остановка — `Ctrl+C` или закрытие окна. Демо-режим хранит данные в отдельной папке `backend/storage/demo` и не затрагивает рабочие данные. Повторные запуски не переустанавливают зависимости. Ручной запуск через `uvicorn` по-прежнему работает — см. `backend/README.md`.

На Linux/macOS можно запустить `python start.py` (нужен Python 3.10+), либо использовать команды из `backend/README.md`.

### Проверка с Rust-движком

Запустить сервер и дважды щёлкнуть `start_engine.bat`. Скрипт покажет список видео из `docs/demo`, попросит выбрать нужное, сам выставит `ORT_DYLIB_PATH`, проверит модель и сборку, а если сервер не запущен — поднимет его. Интерфейс автоматически переключится на видео, которое обрабатывает движок.

> Не запускайте `start_engine.bat` поверх режима «Демонстрация». Синтетический `demo.py` и реальный Rust-движок будут одновременно отправлять `occupancy`/`heartbeat`. Сначала остановите демо через `Ctrl+C`.

- `start_engine.bat` — выбор видео и обычный прогон в реальном времени;
- `start_engine.bat fast` — ускоренный прогон;
- `start_engine.bat demo_parking.mp4` — сразу заданное видео;
- `start_engine.bat fast new_parking.mp4` — ускоренный прогон заданного видео.

Видео для теста кладутся в `docs/demo/*.mp4`. Конфигурация зон берётся с сервера, поэтому для другого видео нужно сохранить соответствующий набор зон в редакторе.

### Как добавить новое видео

Положить MP4 (H.264) в `docs/demo/`. Пересобирать ничего не нужно: файл появится в списке `start_engine.bat` при следующем запуске и в выпадающем списке панели «Видео» после обновления страницы. Для нового видео сохраните в редакторе опорный кадр и зоны под его координаты. В Git попадают все `docs/demo/*.mp4`; GitHub принимает файлы до 100 МБ.

## Модель

Финальная модель — YOLO11s, эксперимент `final_s_640`:

- 4 класса: `0 car`, `1 truck`, `2 bus`, `3 motorcycle`;
- вход `1×3×640×640`, letterbox 640, RGB, `/255`;
- `best_nms.onnx` — выход `[1, 300, 6]`, NMS внутри;
- `best_raw.onnx` — выход `[1, 8, 8400]`, NMS делать в Rust;
- NMS-выход в координатах **letterbox 640**, не исходного кадра.

Метрики на отложенном test:

| Класс | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|
| overall | 68.8 % | 46.0 % |
| car | 86.0 % | 61.6 % |
| bus | 87.6 % | 67.2 % |
| truck | 35.6 % | 21.3 % |
| motorcycle | 66.0 % | 33.8 % |

Низкий `truck` связан с различием таксономии UA-DETRAC и COCO: пикапы и фургоны в одном датасете отнесены к `car`, в другом — к `truck`. Для occupancy и нарушений важнее факт детекции ТС и нижняя точка рамки.

## Быстрый старт ML

```powershell
cd C:\parking\ml_ro
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r ml\requirements.txt
```

Экспорт ONNX:

```powershell
python ml\scripts\export_onnx.py --weights ml\runs\final_s_640\weights\best.pt --out-dir ml\models --imgsz 640 --nms-conf 0.10 --nms-iou 0.45 --metrics ml\reports\final_s_640\metrics.json
```

Проверка одного кадра:

```powershell
python ml\scripts\reference_infer.py --model ml\models\best_nms.onnx --source data\test_frames\test_03.jpg --manifest ml\models\model_manifest_latest.json --class-space auto --out ml\reports\smoke --conf 0.25 --iou 0.45 --imgsz 640 --save-preview
```

## Пакет для Rust

В `rust_dev/` лежат:

- `best_nms.onnx`, `best_raw.onnx`;
- `model_manifest_latest.json`;
- `inference.yaml`;
- `preprocess_postprocess.md`;
- `reference_infer.py`;
- `golden/` — 23 пары изображение + JSON;
- `README.md` с контрактом интеграции.

ONNX-файлы исключены из Git из-за размера и приложены к [актуальному релизу](https://github.com/tml011/smart-parking-monitor/releases/latest).

## Документация

- `docs/План_команды_5_дней.md` — роли и график.
- `docs/План_проекта_Smart_Parking.md` — полный пайплайн и контракты.
- `ml/README.md` — ML-часть.
- `rust_dev/README.md` — интеграция с Rust.
