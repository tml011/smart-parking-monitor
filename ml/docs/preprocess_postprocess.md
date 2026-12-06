# Препроцессинг и постпроцессинг ONNX для Rust

Этот документ — контракт между ML и Rust. Если боксы в Rust не совпадают с Python, проверяй пункты по порядку.

## 1. Вход

- Изображение читается как BGR (OpenCV) или RGB — главное, дальше привести к RGB.
- Модель ожидает вход `1 × 3 × 640 × 640`, `float32`, значения `0..1`.
- Letterbox: квадрат 640×640, серый padding `(114, 114, 114)`, изображение центрируется.

Алгоритм letterbox:

```text
scale = min(640 / width, 640 / height)
new_w = round(width * scale)
new_h = round(height * scale)
resized = resize(image, new_w, new_h, INTER_LINEAR)

dw = 640 - new_w
dh = 640 - new_h
left   = round(dw / 2 - 0.1)
right  = round(dw / 2 + 0.1)
top    = round(dh / 2 - 0.1)
bottom = round(dh / 2 + 0.1)

padded = copyMakeBorder(resized, top, bottom, left, right, BORDER_CONSTANT, 114)
rgb = cvtColor(padded, BGR -> RGB)
x = rgb.astype(float32) / 255.0
x = transpose(x, HWC -> CHW)
x = x[None, ...]  # 1x3x640x640
```

Важно: `left/right` и `top/bottom` считаются через `round(... - 0.1)` и `round(... + 0.1)`, как в Ultralytics. Если сделать просто `dw // 2`, на нечётном padding боксы могут сместиться на 1 px.

## 2. Выходы модели

### 2.1. NMS-модель (`*_nms.onnx`) — рекомендуется для ЛР2

Выход обычно `1 × 300 × 6`.

Каждая строка: `[x1, y1, x2, y2, score, class_id]` в координатах **letterbox-изображения 640×640**, а не исходного кадра.

Это важно: даже при `nms=True` модель не знает размер исходного видео. Она видела только тензор 640×640. Поэтому Rust обязан снять padding и разделить на scale. Если отдать в Rust «боксы уже в координатах исходника» — рамки уедут мимо машин.

Постобработка:

1. Для каждой строки: если `score < conf_threshold` — пропустить.
2. `class_id` — ID класса модели. Для `class_space: project4` это 0–3. Для `class_space: coco80` это COCO ID; оставить только 2 (car), 3 (motorcycle), 5 (bus), 7 (truck) и смапить в project ID.
3. Перевести бокс из letterbox-координат в исходные:

```text
x1 = (x1 - left) / scale
y1 = (y1 - top) / scale
x2 = (x2 - left) / scale
y2 = (y2 - top) / scale
```

4. Ограничить координаты: `[0, width]`, `[0, height]`.
5. NMS уже внутри модели, повторно не делать.

Если `ort` в Rust не открывает NMS-модель (встроенный ONNX-оператор NMS иногда капризничает на разных execution providers) — используйте `*_raw.onnx` и сделайте NMS в Rust. Оба файла экспортируются одним скриптом, так что это не блокирует интеграцию.

**Пороги в NMS-модели запечены.** При экспорте мы ставим `conf=0.10` и `iou=0.45`. В Rust/Python можно поднять conf фильтром (например, до 0.25), но нельзя опустить ниже 0.10 или изменить iou без переэкспорта. Значения смотри в `nms_export` манифеста.

### 2.2. Raw-модель (`*_raw.onnx`) — для ЛР3, если нужен свой NMS

Выход обычно `1 × (4 + nc) × anchors`, например `1 × 8 × 8400` для 4 классов.

Каждая колонка: `[cx, cy, w, h, score_class_0, ..., score_class_n]`.

Постобработка:

1. Транспонировать в `[anchors, 4 + nc]`.
2. Для каждой строки: `class_id = argmax(scores)`, `score = max(scores)`.
3. Отфильтровать `score < conf_threshold`.
4. `cx,cy,w,h -> x1,y1,x2,y2`.
5. Class-aware NMS с `iou_threshold` (0.45).
6. Перевести боксы из letterbox в исходные координаты, как выше.
7. Ограничить координаты.

## 3. Классы

Главный источник истины — `class_map` в `model_manifest.json`:

```json
{
  "class_map": {
    "2": {"project_id": 0, "name": "car"},
    "3": {"project_id": 3, "name": "motorcycle"},
    "5": {"project_id": 2, "name": "bus"},
    "7": {"project_id": 1, "name": "truck"}
  },
  "ignore_unmapped_classes": true
}
```

Rust читает `class_map` один раз и не переписывает код при переходе `coco80` → `project4`.
Если source class_id нет в `class_map` — детекция игнорируется.

### project4 (fine-tune)

| ID | Класс |
|---:|---|
| 0 | car |
| 1 | truck |
| 2 | bus |
| 3 | motorcycle |

### coco80 (zero-shot `yolo11n.pt`)

Оставить только:

| COCO ID | project ID | Класс |
|---:|---:|---|
| 2 | 0 | car |
| 3 | 3 | motorcycle |
| 5 | 2 | bus |
| 7 | 1 | truck |

Остальные классы COCO игнорировать.

## 4. Формат JSON для Rust

`reference_infer.py` выдаёт:

```json
{
  "schema_version": "1.0",
  "model": "ml/models/best_nms.onnx",
  "output_kind": "nms",
  "class_space": "project4",
  "input_size": [640, 640],
  "image": "frame_0001.jpg",
  "source_image": "data/images/test/frame_0001.jpg",
  "width": 1920,
  "height": 1080,
  "detections": [
    {
      "class_id": 0,
      "source_class_id": 0,
      "class_name": "car",
      "confidence": 0.93,
      "bbox_xyxy": [100.0, 200.0, 220.0, 320.0]
    }
  ]
}
```

`bbox_xyxy` — в координатах исходного изображения, не letterbox.

В `ml/golden` поле `image` относительное и указывает на скопированный рядом файл (`frame_0001.jpg`). Поле `source_image` — исходный путь для трассировки. Rust в golden-тесте открывает `golden_dir / image`.

## 5. Golden-тест для Rust

1. Взять 10–20 изображений из test.
2. Прогнать `reference_infer.py` с `--golden-dir ml/golden`.
3. В Rust-тесте для каждого изображения:
   - загрузить ONNX;
   - выполнить препроцессинг по этому документу;
   - получить детекции;
   - сравнить с golden:
     - класс совпал;
     - IoU боксов > 0.95;
     - `abs(conf - golden_conf) < 0.02`;
     - количество детекций совпадает с допуском ±1.

Если не совпадает:

- проверь BGR/RGB;
- проверь порядок `CHW` vs `HWC`;
- проверь `left/top` и `scale`;
- проверь, не применён ли NMS дважды;
- проверь, не перепутаны `xywh` и `xyxy`;
- проверь `class_space` (COCO80 vs project4).

## 6. Пороги для ЛР2

- `conf_threshold = 0.25` — стартовое значение для детекции.
- `iou_threshold = 0.45` — для NMS raw-модели.
- Для событий/тревог можно поднять conf до 0.5, чтобы меньше ложных срабатываний.
- Все пороги хранить в конфиге, не хардкодить в Rust.
