# ML за 5 дней на весь проект: один финальный проход

Дедлайн — 5 дней на **весь** проект (ЛР2 + ЛР3 + ЛР4 + отчёт ЛР5). Поэтому:

- **одна финальная модель**, без итераций `v0.1 → v1.0`;
- **готовый датасет**, а не 150 кадров с телефона;
- **baseline zero-shot** на отложенном test до fine-tune;
- сначала отдать Rust рабочий ONNX, потом улучшать.

## Что нужно от ML

- датасет: готовый парковочный YOLO-датасет + сбалансированные rare-классы + 50–100 своих кадров;
- финальная YOLO11n (при необходимости `imgsz=960` или YOLO11s);
- ONNX raw + NMS, `model_manifest.json` с `class_map`;
- golden 10–20 изображений и `reference_infer.py`;
- baseline zero-shot и финальные метрики на одном и том же test;
- ML-часть декомпозиции IDEF0 уровня A2 и блок-схемы;
- 5 пунктов ЛР4: выборка, примеры, таблица по типам данных, таблица по кейсам, все метрики;
- таблица «сделано нами / библиотекой».

Чего **не делать** в MVP: CVAT с долгим развёртыванием (хватит Roboflow/AnyLabeling), PostgreSQL (SQLite), мультикамера, нагрузочный тест 100 событий/мин, `model_card.md`, INT8/TensorRT, большое ablation-study.

## План на 5 дней

| День | ML | Параллельно |
|---|---|---|
| **1** | venv + PyTorch cu128. Экспорт стокового `yolo11n_nms.onnx` + manifest + reference, сразу отдать Rust и сверить 1 кадр. Собрать датасет: UA-DETRAC/VisDrone/vehicle detection + rare-классы + свои кадры, split train/val/test. | Rust: захват MP4 + `ort` + обратный letterbox. Бэк: редактор зон + FastAPI/SQLite. |
| **2** | Baseline zero-shot на test. Обучение финальной YOLO11n. Если mAP@0.5 < 0.90 — `imgsz=960` или YOLO11s. Отдать Rust `best_nms.onnx` + golden. Закрыть ML-часть A2 и блок-схемы. | Rust: трекер + полигоны + универсальный таймер. Бэк: A1/A4, дашборд, журнал. |
| **3** | Помочь с порогами conf/iou на реальном видео. Скрипт прогона test по подмножествам (день/ночь, крупно/мелко, перекрытия, угол). | Все: сквозная интеграция ЛР3. |
| **4** | Посчитать и оформить все 5 пунктов ЛР4 + метрики. | Rust: FPS/память Full HD, ложные события. Бэк: скриншоты, UML, багфикс. |
| **5** | ML-разделы и таблица «сделано нами / библиотекой». Репетиция на новом видео. | Все: единый отчёт 8–12 стр., титул с 3 авторами, СДО. |

## 1. Окружение

RTX 5060 Ti — Blackwell, нужен PyTorch CUDA 12.8+.

**Важно:** нужен **Python 3.12**, не 3.14. Под 3.14 у PyTorch `cu128` и `onnxruntime` часто нет готовых колёс. Проверь:

```powershell
py -0p
py -3.12 --version
```

Если 3.12 нет — поставь с python.org и создавай venv только через `py -3.12`.

```powershell
cd C:\parking\ml_ro
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r ml\requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

`onnxruntime-gpu` в requirements **не нужен**: оба Python-скрипта по умолчанию работают на `CPUExecutionProvider`, а на Windows GPU-ORT требует отдельные CUDA/cuDNN DLL и конфликтует с PyTorch. Обучение и валидация идут через PyTorch CUDA 12.8.

Путь без кириллицы/пробелов/OneDrive обязателен.

## 2. Первый час: zero-shot ONNX для Rust

```powershell
python ml\scripts\export_onnx.py --weights yolo11n.pt --out-dir ml\models --imgsz 640
```

Получишь `yolo11n_raw.onnx`, `yolo11n_nms.onnx`, `model_manifest_latest.json` с `class_map` для COCO80.

Отдать Rust:

- `ml\models\yolo11n_nms.onnx`;
- `ml\models\model_manifest_latest.json`;
- `ml\configs\inference.yaml`;
- `ml\docs\preprocess_postprocess.md`;
- `ml\scripts\reference_infer.py`.

**Важно:** выход NMS-модели `[1, 300, 6]` — это `[x1,y1,x2,y2,conf,class_id]` в координатах **letterbox 640×640**, а не исходного кадра. Rust обязан снять padding и разделить на scale. См. `docs/preprocess_postprocess.md`.

## 3. Данные

### 3.1. Готовый датасет

**Осторожно с PKLot на Roboflow/Kaggle:** в большинстве сборок размечены *парковочные места* (`space-empty` / `space-occupied`), а не все ТС в кадре. Если оставить `space-empty` — детектор сломается. Если перемапить `space-occupied → car`, машины в проезде останутся без разметки, и модель научится их игнорировать — а на них завязаны нарушения.

Бери датасеты, где размечены **все ТС в кадре** с ракурса камер:

- UA-DETRAC;
- VisDrone (отфильтровать `car/van/truck/bus/motor` и свести в 4 класса);
- Roboflow Universe именно по *vehicle detection*.

Перед скачиванием посмотри 10–15 превью: машины в проездах тоже должны быть обведены.

Цель: **1500–3000 изображений**. На RTX 5060 Ti это обучение всё равно быстрое; душить выборку до 150 кадров смысла нет.

### 3.2. Rare-классы

В парковочном датасете может не быть `truck`, `bus`, `motorcycle`. Добавь сбалансированную подвыборку из COCO/открытых vehicle-датасетов, иначе модель забудет эти классы, а таблицы ЛР4 по классам будут провальными.

### 3.3. Свои кадры

50–100 кадров с разных видео/ракурсов/времени суток:

- часть в train;
- часть обязательно в **отложенный test** — для честных таблиц «день/ночь, крупно/мелко, перекрытия, угол».

Предразметка:

```powershell
python ml\scripts\prelabel.py --source data\frames --model yolo11x.pt --out data\labels_source --preview data\preview_pre --conf 0.25
```

Потом быстро поправить явные ошибки в Roboflow/AnyLabeling. Не разворачивай CVAT на 5 дней.

### 3.4. Сплит

Используй готовые train/val/test датасета, если они есть. Для своих кадров:

```powershell
python ml\scripts\dataset_tools.py split --images data\frames --labels data\labels_source --out data --group-regex "^([^_]+)" --seed 42 --clean
```

`--clean` удаляет старые `data/images`, `data/labels`, `data/splits` перед повторным сплитом. Исходная разметка `data/labels_source` не трогается. Без `--clean` скрипт предупредит, что старые файлы могут остаться и утечь в test.

Если групп меньше 3 (1–2 видео), скрипт сделает непрерывный временной сплит, но это плохой вариант: кадры почти одинаковые. Лучше добавь сцены/камеры/дни, чтобы test был честным.

## 4. Baseline zero-shot

`reference_infer.py` только прогоняет инференс и не считает метрики. Для честного baseline используй `evaluate_zero_shot.py`: он временно ремапит test-лейблы `project4 → COCO` (`0→2, 1→7, 2→5, 3→3`) и запускает `yolo val` с `classes=[2,3,5,7]`.

```powershell
python ml\scripts\evaluate_zero_shot.py --weights yolo11n.pt --data ml\configs\dataset.yaml --split test --out ml\reports\baseline_zero_shot
```

Получишь `mAP@0.5`, `mAP@0.5:0.95`, `P`, `R` для car/truck/bus/motorcycle. Это цифры «до» для ЛР4. Потом сравнишь с fine-tune.

## 5. Обучение финальной модели

Отредактируй `ml\configs\dataset.yaml`.

```powershell
yolo detect train model=yolo11n.pt data=ml\configs\dataset.yaml epochs=100 imgsz=640 batch=24 workers=8 cache=ram patience=20 cos_lr=True close_mosaic=10 seed=42 device=0 project=ml\runs name=final_n_640
```

Если `mAP@0.5 < 0.90`:

1. проверь разметку и class_map;
2. `imgsz=960`;
3. `yolo11s.pt`;
4. добавь сложные кадры.

## 6. Метрики

```powershell
python ml\scripts\evaluate.py --weights ml\runs\final_n_640\weights\best.pt --data ml\configs\dataset.yaml --split test --out ml\reports\final_n_640
```

Для ЛР2/ЛР4: `mAP@0.5`, `mAP@0.5:0.95`, `P`, `R`, `F1`, confusion matrix, per-class.

## 7. ONNX финальной модели

```powershell
python ml\scripts\export_onnx.py --weights ml\runs\final_n_640\weights\best.pt --out-dir ml\models --imgsz 640 --nms-conf 0.10 --nms-iou 0.45 --metrics ml\reports\final_n_640\metrics.json
```

В `nms=True` модели пороги `conf/iou` запекаются в ONNX-граф. Поэтому запекаем низкий `conf=0.10` и рабочий `iou=0.45`, а реальный `conf=0.25` применяем в Rust/Python из `inference.yaml`. Поднять conf фильтром можно, опустить ниже запечённого или изменить iou — только переэкспортом.

Теперь `class_space = project4`, `class_map` = `{0:car, 1:truck, 2:bus, 3:motorcycle}`. Rust не меняет код, просто читает новый manifest.

## 8. Golden

```powershell
python ml\scripts\reference_infer.py --model ml\models\best_nms.onnx --source data\images\test --manifest ml\models\model_manifest_latest.json --class-space auto --golden-dir ml\golden --out ml\reports\onnx_predictions --conf 0.25 --iou 0.45 --imgsz 640 --limit 20 --save-preview
```

`--limit 20` обязателен: иначе в `ml/golden` попадут JSON-ы на весь test. Скрипт копирует сами изображения в `ml/golden` и пишет в JSON относительный `image`, поэтому папка самодостаточна для Rust: `golden/0001.jpg` + `golden/0001.json`. Подпапки сохраняются, коллизий имён нет.

Rust сравнивает класс, IoU > 0.95, confidence ±0.02.

## 9. ML-часть ЛР2

Это **декомпозиция IDEF0 1-го и 2-го уровня**, а не стандарты IDEF1/IDEF2.

- A0 уже есть в ЛР1.
- Уровень 1: A1–A4.
- Уровень 2: детализируй A2 «Распознать и отследить ТС»:
  A21 захват кадра, A22 препроцессинг, A23 инференс, A24 постобработка/NMS, A25 трекинг.
- Блок-схема: кадр → letterbox → ONNX → confidence → NMS → боксы → трекер → зоны → occupancy → нарушения. В части распознавания — подробно, с ветвлениями.
- В отчёте: датасет, baseline vs fine-tune, гиперпараметры, метрики, ошибки, ограничения.
- Таблица «сделано нами / библиотекой»: датасет/анализ — нами; YOLO, обучение, аугментации, экспорт — Ultralytics; инференс — ONNX Runtime.

## 10. Универсальная логика нарушений

Для Rust не три разных модуля, а одно правило:

> объект находится в зоне типа `X` дольше `max_duration_sec` → событие типа `X`.

В `roi_config.json` у зоны есть `type` и `max_duration_sec`. `no_stop`, `overstay`, `blocking_exit` — это просто разные значения `type`, а не три разные подсистемы.

## 11. Частые грабли

- кириллица/пробелы/OneDrive — в `C:\parking\ml_ro`;
- torch CPU вместо CUDA — ставь `cu128` до Ultralytics;
- 6 колонок в label — для обучения нужны 5;
- COCO ID ≠ project ID — читай `class_map` из manifest;
- NMS-выход в letterbox 640, не в исходном кадре;
- если `ort` не открывает NMS-модель — бери raw ONNX и делай NMS в Rust;
- случайный сплит — утечка почти одинаковых кадров;
- 1–2 видео — не хватит на честный test;
- редкие классы без данных — провал в таблицах ЛР4.
