# Smart Parking Monitor — ML handoff для Rust

Модели также приложены к релизу: https://github.com/tml011/smart-parking-monitor/releases/tag/v1.0.0

## Что внутри

| Файл | Назначение |
|---|---|
| `best_nms.onnx` | Финальная YOLO11s, NMS уже внутри, выход `[1, 300, 6]` |
| `best_raw.onnx` | То же без NMS, выход `[1, 8, 8400]` — fallback, если `ort` не открывает NMS-оператор |
| `model_manifest_latest.json` | Контракт: классы, `class_map`, размеры, координаты, пороги, метрики |
| `inference.yaml` | Рабочие пороги и путь к модели |
| `preprocess_postprocess.md` | Точный препроцессинг и постпроцессинг |
| `reference_infer.py` | Python-эталон, с которым можно сверять Rust |
| `golden/` | 23 изображения + JSON с ожидаемыми детекциями |

## Модель

- Архитектура: YOLO11s.
- Эксперимент: `final_s_640`, `freeze=10`, AdamW, `lr0=0.001`.
- Классы: `0 car`, `1 truck`, `2 bus`, `3 motorcycle`.
- Вход: `1 × 3 × 640 × 640`, float32, RGB, `/255`, NCHW.
- Letterbox: квадрат 640×640, padding 114, центрирование.
- Выход NMS: `[1, 300, 6]` — `[x1, y1, x2, y2, score, class_id]` в координатах **letterbox 640×640**.
- Выход raw: `[1, 8, 8400]` — `[cx, cy, w, h, score_class_0..3]` в координатах letterbox.

## Главное, что нельзя перепутать

1. **NMS-выход не в координатах исходного кадра.** Нужно:
   ```text
   x = (x - left) / scale
   y = (y - top) / scale
   ```
   затем `clip(0, width)` / `clip(0, height)`.
2. **Классы читать из `class_map` манифеста**, не хардкодить.
3. **В NMS-ONNX пороги запечены:** `conf=0.10`, `iou=0.45`. Рабочий `conf=0.25` можно применить фильтром сверху. Опустить ниже 0.10 или изменить `iou` без переэкспорта нельзя.
4. Если `ort` не открывает NMS-модель — использовать `best_raw.onnx` и сделать NMS в Rust (IoU 0.45, class-aware).

## Быстрая проверка

Один кадр:

```powershell
.\.venv\Scripts\python.exe reference_infer.py `
  --model best_nms.onnx `
  --source ..\data\test_frames\test_03.jpg `
  --manifest model_manifest_latest.json `
  --class-space auto `
  --out smoke `
  --conf 0.25 --iou 0.45 --imgsz 640 --save-preview
```

Golden-тест: для каждого `golden/*.jpg` открыть `golden/*.json` и сравнить:

- класс совпал;
- IoU боксов > 0.95;
- `abs(conf - golden_conf) < 0.02`;
- количество детекций совпадает с допуском ±1.

`golden` содержит 20 изображений из test (по 5 на класс, где возможно) + 3 реальных кадра `data/test_frames`.

## Метрики на test 490

| Класс | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|
| overall | 68.8 % | 46.0 % |
| car | 86.0 % | 61.6 % |
| bus | 87.6 % | 67.2 % |
| truck | 35.6 % | 21.3 % |
| motorcycle | 66.0 % | 33.8 % |

`truck` низкий из-за конфликта таксономии UA-DETRAC/COCO (пикапы/фургоны), а не из-за пропуска объектов: по confusion matrix ~97 % грузовиков детектируются, но часть относится к `car`. Для occupancy/нарушений это не критично: важен факт детекции и нижняя точка рамки.

## SHA256

Смотри `model_manifest_latest.json` → `files.raw.sha256` и `files.nms.sha256`.

## Если нужен ONNX Runtime

- Рекомендуется `ort` с фичей `load-dynamic`, чтобы не собирать ONNX Runtime из исходников.
- Для видео на Windows проще `ffmpeg-sidecar`, чем `opencv`/`ffmpeg-next`.
