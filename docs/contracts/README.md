# Контракт части 2 → Rust

Версия прототипа: 0.1.0, одна камера `cam-01`. HTTP ingest → SQLite → WebSocket для браузера. Сервер не выполняет инференс. События и ROI соответствуют `docs/ПЕРЕДАЧА_КОМАНДЕ.md`; форматы occupancy/heartbeat/upload ниже добавлены для первой интеграции и требуют проверки с реальным producer команды.

## Конфигурация

`GET /api/v1/config` возвращает объект `roi_config.json` и заголовок `ETag` — номер редакции. Движок может брать JSON по HTTP либо из экспортированного файла. После изменения зон движок должен перечитать конфигурацию и сбросить/пересчитать состояние геометрии и таймеров. Сервис сбрасывает предыдущую занятость, пока не поступит новый полный снимок.

Координаты полигонов и `bbox` — пиксели опорного исходного кадра. Если разрешение видео отличается, Rust масштабирует x на `frame_width/reference_width`, y на `frame_height/reference_height`; при отправке bbox обратно приводит его к координатам опорного кадра. Координаты letterbox 640×640 в API не передаются.

`reference_frame.image` — имя файла в сервере для UI. Rust может его игнорировать; это поле не является путём к локальному кадру движка.

Тип зоны → тип события:

| Зона | Событие после превышения лимита |
|---|---|
| `parking` | `overstay` |
| `no_stop` | `no_stop` |
| `exit` | `blocking_exit` |

`anchor=bottom_center`, `min_overlap`, `allowed_classes`, `enabled`, `max_duration_sec` сохраняются редактором. Решение о принадлежности зоне и нарушении принимает движок. Пустой `allowed_classes` означает отсутствие ограничения. Дополнительный тип события «неверный класс» в этом MVP не введён.

## Снимки и события

1. `POST /api/v1/ingest/snapshots`, тело — байты JPEG/PNG, `Content-Type: image/jpeg` либо `image/png`.
2. Ответ 201: `{"image":"<32 hex>.jpg","width":1280,"height":720,"path":"snapshots/<32 hex>.jpg"}`.
3. Повторить для crop, если нужен.
4. `POST /api/v1/ingest/events`, тело — `event.example.json`; заменить `full_frame_path` и `crop_path` на выданные пути. `null` разрешён для проверки без снимков.

Сервер не читает пути на диске Rust. Полный путь вроде `C:\engine\snapshots\frame.jpg` не принимается. URL просмотра: `/media/` + значение `path`.

Новый event: 201, `{"created":true,"event":{...}}`. Повторный `event_id`: 200, `{"created":false,"event":{...}}`. При повторе исходный payload не обновляется, решение оператора сохраняется. Producer повторяет отправку с тем же ID после сетевой ошибки; новый ID — новое нарушение. Для очереди ретраев сохраняйте уже выданные пути к снимкам. При неясном результате загрузки снимка повторная загрузка может создать неиспользуемый файл.

Даты — ISO 8601 **с часовым поясом**, например `2026-12-06T12:00:00Z`. `track_id >= 0`, `confidence` в `[0,1]`, `bbox=[x1,y1,x2,y2]` с положительной площадью внутри опорного кадра. Зона должна существовать, быть включена и соответствовать типу события. `event_id`, `zone_id`: латиница/цифры/`_.:-`, до 128 символов.

## Занятость

`POST /api/v1/ingest/occupancy` принимает **полный** снимок всех включённых зон, включая `no_stop` и `exit`:

```json
{
  "camera_id": "cam-01",
  "timestamp": "2026-12-06T12:00:00Z",
  "video_time_sec": 12.5,
  "video_name": "new_parking.mp4",
  "zones": [
    {"zone_id": "P-001", "status": "free", "track_ids": []},
    {"zone_id": "F-001", "status": "violation", "track_ids": [42]},
    {"zone_id": "E-001", "status": "occupied", "track_ids": [43]}
  ]
}
```

Разрешены `free`, `occupied`, `violation`. До первого снимка UI показывает «Нет данных». Для занятости счётчики free/occupied учитывают только `parking`; нарушение на парковочном месте входит в occupied. Счётчик нарушений показывает количество зон `violation`, а не число карточек в журнале. `track_ids` используются для подробностей зоны.

Отправлять раз в 1–2 секунды или при изменении, используя строго возрастающий timestamp. Старый/повторный timestamp → 409, неполный набор/неизвестные/повторяющиеся зоны → 422. После изменения конфигурации отправить новый полный снимок. Состояние `violation` должен выставить движок; событие в журнале само по себе не меняет занятость, чтобы не оставлять зону навечно красной.

Поля `video_time_sec` и `video_name` необязательные. `video_name` — имя файла из `docs/demo`, который обрабатывает движок; UI автоматически переключает панель видео на него, если включена «Синхронизация».

## Телеметрия

`POST /api/v1/ingest/heartbeat`:

```json
{"camera_id":"cam-01","timestamp":"2026-12-06T12:00:00Z","video_time_sec":12.5,"video_name":"new_parking.mp4","fps":25.0,"latency_ms":18.4,"status":"ok"}
```

Статусы `ok`, `degraded`, `error`; FPS и задержка неотрицательные. Отправлять каждые 2–5 секунд со строго возрастающим timestamp. Старые heartbeat отклоняются с 409. Время последнего получения фиксирует сервер (`received_at`); через 15 секунд без heartbeat UI показывает отсутствие связи. Это не удаляет сохранённые события.

## Браузер / оператор

| Endpoint | Назначение |
|---|---|
| `GET /api/v1/state` | Конфигурация, редакция, последняя занятость и heartbeat |
| `GET /api/v1/events` | Фильтры `camera_id`, `type`, `status`, `from`, `to`; `limit` 1–200, `offset` |
| `GET /api/v1/events/{id}` | Карточка |
| `PATCH /api/v1/events/{id}` | `{"status":"new" | "confirmed" | "dismissed"}` |
| `PUT /api/v1/config` | Объект ROI, опциональный `If-Match` для проверки редакции |
| `POST /api/v1/reference-frame` | Бинарный JPEG/PNG, возвращает имя и размеры для `reference_frame` |
| `WS /ws/live` | Live-обновления для UI |

WebSocket — выход сервера для браузера. Входные события движка идут через HTTP согласно актуальному handoff. Если Rust уже реализует только WebSocket-публикацию, понадобится отдельно согласовать адаптер.

Первая WS-посылка: `{"type":"state","data":{...как GET /state...}}`. Далее `event`, `event_updated`, `occupancy`, `heartbeat`, `config` с объектом `data`. Для `config` дополнительно `revision`. Каждые 15 секунд без данных приходит `ping`. Медленному клиенту вместо накопленной очереди приходит `resync` с полным state; при переподключении UI перечитывает и журнал.

HTTP-коды: 404 — объект/файл не найден; 409 — старая редакция/временная метка; 413 — изображение больше 12 MiB; 422 — неверный контракт. Дополнительные поля JSON отклоняются, поэтому изменение форматов нужно согласовывать. Машиночитаемые схемы лежат рядом; актуальная интерактивная схема всего API доступна в `/docs`.

## Быстрый запрос из PowerShell

Сначала импортировать `roi_config.example.json` через редактор или API:

```powershell
$base = 'http://127.0.0.1:8000'
$roi = Get-Content docs\contracts\roi_config.example.json -Raw -Encoding UTF8
Invoke-RestMethod "$base/api/v1/config" -Method Put -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($roi))
$event = Get-Content docs\contracts\event.example.json -Raw -Encoding UTF8
Invoke-RestMethod "$base/api/v1/ingest/events" -Method Post -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($event))
```

Это создаст карточку без снимка. Повтор запроса с тем же ID не создаст дубль. Полное демо со снимками: `python -m backend.demo --live` на пустом хранилище.
