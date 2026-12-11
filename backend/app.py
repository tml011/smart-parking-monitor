"""Local single-camera FastAPI service. Run from repository root with uvicorn."""
import asyncio
import io
import json
import os
import sqlite3
import uuid
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from .models import Event, EventPatch, Heartbeat, Occupancy, ROIConfig, aware

ROOT = Path(__file__).resolve().parent
DEMO_VIDEO_DIR = ROOT.parent / "docs" / "demo"
MAX_IMAGE_BYTES = 12 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 32_000_000


def now():
    return datetime.now(timezone.utc).isoformat()


def create_app(storage_dir: Path | None = None):
    storage = Path(storage_dir or os.environ.get("PARKING_STORAGE", ROOT / "storage")).resolve()
    peers: set[asyncio.Queue] = set()
    lock = asyncio.Lock()

    @contextmanager
    def db():
        conn = sqlite3.connect(storage / "parking.sqlite3", timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def config(conn):
        row = conn.execute("SELECT config, revision FROM cameras WHERE id='cam-01'").fetchone()
        return json.loads(row["config"]), row["revision"]

    def latest(conn, table):
        row = conn.execute(f"SELECT payload FROM {table} ORDER BY id DESC LIMIT 1").fetchone()
        return json.loads(row[0]) if row else None

    def state():
        with db() as conn:
            cfg, revision = config(conn)
            return {"config": cfg, "revision": revision,
                    "occupancy": latest(conn, "occupancy_snapshots"),
                    "heartbeat": latest(conn, "heartbeats"), "server_time": now()}

    def broadcast(message):
        # Slow clients lose intermediate messages, then reconnect for a fresh snapshot.
        for queue in tuple(peers):
            try:
                queue.put_nowait(message)
            except asyncio.QueueFull:
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait({"type": "resync", "data": state()})

    @asynccontextmanager
    async def lifespan(app):
        storage.mkdir(parents=True, exist_ok=True)
        for folder in ("snapshots", "reference"):
            (storage / folder).mkdir(exist_ok=True)
        with db() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS cameras(id TEXT PRIMARY KEY, config TEXT NOT NULL, revision INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS zones(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events(event_id TEXT PRIMARY KEY, camera_id TEXT NOT NULL,
                    type TEXT NOT NULL, status TEXT NOT NULL, detected_at TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS events_filter ON events(camera_id, type, status, detected_at);
                CREATE TABLE IF NOT EXISTS occupancy_snapshots(id INTEGER PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS heartbeats(id INTEGER PRIMARY KEY, payload TEXT NOT NULL);
            """)
            initial = ROIConfig(reference_frame={"width": 1280, "height": 720}).model_dump_json()
            conn.execute("INSERT OR IGNORE INTO cameras VALUES ('cam-01', ?, 1)", (initial,))
        yield

    app = FastAPI(title="Smart Parking Monitor · Part 2", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Pydantic's ValueError context is not itself JSON serializable.
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]})

    @app.get("/api/v1/state")
    async def get_state():
        return state()

    @app.get("/api/v1/config")
    async def get_config():
        with db() as conn:
            cfg, revision = config(conn)
        return JSONResponse(cfg, headers={"ETag": str(revision)})

    @app.put("/api/v1/config")
    async def put_config(value: ROIConfig, request: Request):
        async with lock:
            image = value.reference_frame.image
            if image:
                path = storage / "reference" / image
                if not path.is_file():
                    raise HTTPException(422, "Upload reference image first")
                with Image.open(path) as im:
                    if im.size != (value.reference_frame.width, value.reference_frame.height):
                        raise HTTPException(422, "Reference dimensions do not match the image")
            with db() as conn:
                _, revision = config(conn)
                expected = request.headers.get("if-match")
                if expected and expected != str(revision):
                    raise HTTPException(409, "Configuration changed. Reload before saving.")
                cfg = value.model_dump(mode="json")
                conn.execute("UPDATE cameras SET config=?, revision=revision+1 WHERE id='cam-01'", (json.dumps(cfg),))
                conn.execute("DELETE FROM zones")
                conn.executemany("INSERT INTO zones VALUES (?,?)", [(z.id,z.model_dump_json()) for z in value.zones])
                # Occupancy is invalid after a geometry change; wait for the engine's next complete snapshot.
                conn.execute("DELETE FROM occupancy_snapshots")
            broadcast({"type": "config", "data": cfg, "revision": revision+1})
            return JSONResponse(cfg, headers={"ETag": str(revision+1)})

    async def upload(request: Request, folder: str):
        data = bytearray()
        async for part in request.stream():
            data.extend(part)
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(413, "Image exceeds 12 MiB")
        try:
            with Image.open(io.BytesIO(data)) as original:
                if original.format not in ("JPEG", "PNG"):
                    raise ValueError("Only JPEG and PNG are accepted")
                if max(original.size) > 8192:
                    raise ValueError("Image side exceeds 8192 pixels")
                original.load()
                im = original.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise HTTPException(422, "Invalid image: use JPEG/PNG up to 8192 pixels per side") from exc
        name = f"{uuid.uuid4().hex}.jpg"
        im.save(storage / folder / name, "JPEG", quality=90)
        return {"image": name, "width": im.width, "height": im.height, "path": f"{folder}/{name}"}

    @app.post("/api/v1/reference-frame", status_code=201)
    async def reference_upload(request: Request):
        return await upload(request, "reference")

    @app.post("/api/v1/ingest/snapshots", status_code=201)
    async def snapshot_upload(request: Request):
        return await upload(request, "snapshots")

    @app.get("/api/v1/videos")
    async def videos():
        return sorted(p.name for p in DEMO_VIDEO_DIR.glob("*.mp4") if p.is_file())

    @app.get("/media/demo-video/{name}")
    async def demo_video(name: str):
        if Path(name).name != name or not name.lower().endswith(".mp4"):
            raise HTTPException(404)
        folder = DEMO_VIDEO_DIR.resolve()
        path = (folder / name).resolve()
        if path.parent != folder or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="video/mp4")

    @app.get("/media/{folder}/{name}")
    async def media(folder: str, name: str):
        if folder not in ("snapshots", "reference") or len(name) != 36 or not name.endswith(".jpg") or any(c not in "0123456789abcdef" for c in name[:-4]):
            raise HTTPException(404)
        path = storage / folder / name
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/jpeg")

    def check_snapshot(path):
        if path is None:
            return
        parts = path.split("/")
        if len(parts) != 2 or parts[0] != "snapshots" or len(parts[1]) != 36 or not parts[1].endswith(".jpg") or any(c not in "0123456789abcdef" for c in parts[1][:-4]):
            raise HTTPException(422, "Snapshot path must come from POST /api/v1/ingest/snapshots")
        if not (storage / path).is_file():
            raise HTTPException(422, "Snapshot does not exist: upload it first")

    @app.post("/api/v1/ingest/events")
    async def ingest_event(value: Event):
        async with lock:
            with db() as conn:
                existing = conn.execute("SELECT payload FROM events WHERE event_id=?", (value.event_id,)).fetchone()
                if existing:
                    return {"created": False, "event": json.loads(existing[0])}
                cfg, _ = config(conn)
                zone = next((z for z in cfg["zones"] if z["id"] == value.zone_id and z["enabled"]), None)
                if not zone or {"parking":"overstay", "exit":"blocking_exit", "no_stop":"no_stop"}[zone["type"]] != value.type:
                    raise HTTPException(422, "Unknown/disabled zone or incompatible event type")
                ref = cfg["reference_frame"]
                if value.bbox[2] > ref["width"] or value.bbox[3] > ref["height"]:
                    raise HTTPException(422, "bbox exceeds reference dimensions")
                check_snapshot(value.full_frame_path)
                check_snapshot(value.crop_path)
                event = value.model_dump(mode="json")
                # Normalize offsets so chronological SQLite comparisons are correct.
                for key in ("started_at", "detected_at", "ended_at"):
                    if event[key]:
                        event[key] = getattr(value,key).astimezone(timezone.utc).isoformat()
                event["received_at"] = now()
                conn.execute("INSERT INTO events VALUES (?,?,?,?,?,?)", (value.event_id, value.camera_id, value.type, "new", event["detected_at"], json.dumps(event)))
            broadcast({"type": "event", "data": event})
            return JSONResponse({"created": True, "event": event}, status_code=201)

    @app.get("/api/v1/events")
    async def list_events(camera_id: str | None = None, type: str | None = None, status: str | None = None,
                          from_: datetime | None = Query(None, alias="from"), to: datetime | None = None,
                          limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
        clauses, params = [], []
        for field, value in (("camera_id",camera_id),("type",type),("status",status)):
            if value:
                clauses.append(f"{field}=?")
                params.append(value)
        for field, operator in ((from_,">="),(to,"<=")):
            if field:
                try:
                    stamp = aware(field).astimezone(timezone.utc).isoformat()
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                clauses.append(f"detected_at {operator} ?")
                params.append(stamp)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with db() as conn:
            total = conn.execute("SELECT COUNT(*) FROM events"+where, params).fetchone()[0]
            rows = conn.execute("SELECT payload FROM events"+where+" ORDER BY detected_at DESC, event_id DESC LIMIT ? OFFSET ?", [*params,limit,offset]).fetchall()
        return {"items": [json.loads(r[0]) for r in rows], "total": total, "limit": limit, "offset": offset}

    @app.get("/api/v1/events/{event_id}")
    async def get_event(event_id: str):
        with db() as conn:
            row = conn.execute("SELECT payload FROM events WHERE event_id=?", (event_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Event not found")
        return json.loads(row[0])

    @app.patch("/api/v1/events/{event_id}")
    async def patch_event(event_id: str, value: EventPatch):
        async with lock:
            event = await get_event(event_id)
            event.update(status=value.status, reviewed_at=now())
            with db() as conn:
                conn.execute("UPDATE events SET status=?, payload=? WHERE event_id=?", (value.status,json.dumps(event),event_id))
            broadcast({"type":"event_updated", "data":event})
            return event

    @app.post("/api/v1/ingest/occupancy")
    async def ingest_occupancy(value: Occupancy):
        async with lock:
            with db() as conn:
                cfg, _ = config(conn)
                expected = {z["id"] for z in cfg["zones"] if z["enabled"]}
                if {z.zone_id for z in value.zones} != expected:
                    raise HTTPException(422, "Send a complete snapshot of all enabled zones")
                previous = latest(conn, "occupancy_snapshots")
                if previous and value.timestamp <= datetime.fromisoformat(previous["timestamp"]):
                    raise HTTPException(409, "Stale occupancy timestamp")
                payload = value.model_dump(mode="json")
                payload["received_at"] = now()
                conn.execute("INSERT INTO occupancy_snapshots(payload) VALUES (?)", (json.dumps(payload),))
                conn.execute("DELETE FROM occupancy_snapshots WHERE id NOT IN (SELECT id FROM occupancy_snapshots ORDER BY id DESC LIMIT 1000)")
            broadcast({"type":"occupancy", "data":payload})
            return {"ok":True}

    @app.post("/api/v1/ingest/heartbeat")
    async def ingest_heartbeat(value: Heartbeat):
        async with lock:
            payload = value.model_dump(mode="json")
            payload["received_at"] = now()
            with db() as conn:
                previous = latest(conn, "heartbeats")
                if previous and value.timestamp <= datetime.fromisoformat(previous["timestamp"]):
                    raise HTTPException(409, "Stale heartbeat timestamp")
                conn.execute("INSERT INTO heartbeats(payload) VALUES (?)", (json.dumps(payload),))
                conn.execute("DELETE FROM heartbeats WHERE id NOT IN (SELECT id FROM heartbeats ORDER BY id DESC LIMIT 100)")
            broadcast({"type":"heartbeat", "data":payload})
            return {"ok":True}

    @app.websocket("/ws/live")
    async def websocket(ws: WebSocket):
        await ws.accept()
        queue = asyncio.Queue(maxsize=32)
        async with lock:
            peers.add(queue)
            queue.put_nowait({"type":"state", "data":state()})

        async def sender():
            while True:
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    message = {"type":"ping", "server_time":now()}
                await asyncio.wait_for(ws.send_json(message), timeout=5)

        async def receiver():
            while True:
                await ws.receive_text()

        tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (WebSocketDisconnect, RuntimeError, asyncio.TimeoutError):
            pass
        finally:
            peers.discard(queue)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    @app.get("/")
    async def index():
        return FileResponse(ROOT / "static" / "index.html")

    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    return app


app = create_app()
