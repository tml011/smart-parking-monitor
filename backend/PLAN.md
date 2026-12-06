# Backend + разметка

Ветка для разработки FastAPI/SQLite, дашборда и редактора зон.

## С чего начать

1. Прочитать `docs/ПЕРЕДАЧА_КОМАНДЕ.md`, раздел 4.
2. Посмотреть контракты:
   - `roi_config.json` — раздел 4.1;
   - event JSON — раздел 5;
   - API — раздел 4.2.
3. Не трогать ML-часть, `val`/`test` и датасет.

## Задачи

- [ ] Редактор зон на HTML5 Canvas (вкладка в дашборде) или один минимальный PyQt-редактор.
- [ ] `roi_config.json` для тестового видео.
- [ ] FastAPI + SQLite: `cameras`, `zones`, `events`, `occupancy_snapshots`.
- [ ] Ingest endpoints с идемпотентностью по `event_id`.
- [ ] Журнал событий, карточка события, снимок, подтверждение.
- [ ] WebSocket `/ws/live`.
- [ ] Дашборд: камера, ROI overlay, счётчики, журнал.
- [ ] Mock event через `curl` виден в UI.
- [ ] A1/A4, UML/диаграмма классов.
- [ ] Скриншоты и сборка отчёта.

## Структура

```text
backend/
  app/
    main.py
    models.py
    schemas.py
    api/
    services/
    ws/
  tests/
  templates/
  static/
  storage/snapshots/
```

## Git

```powershell
git checkout feature/backend-markup
git pull origin feature/backend-markup
git add .
git commit -m "Краткое описание изменений"
git push origin feature/backend-markup
```

Перед коммитом проверить `git status`: не должны попадать `data/`, `runs/`, `*.pt`, `*.onnx`, `.venv/`.
