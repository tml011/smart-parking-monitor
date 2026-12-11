import io
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import create_app


@pytest.fixture
def config():
    return {"schema_version":"1.0","camera_id":"cam-01","reference_frame":{"width":1280,"height":720},
            "zones":[{"id":key,"name":key,"type":kind,"polygon":[[0,0],[300,0],[300,300],[0,300]]}
                     for key,kind in [("P-001","parking"),("F-001","no_stop"),("E-001","exit")]]}


@pytest.fixture
def client(tmp_path, config):
    with TestClient(create_app(tmp_path)) as client:
        assert client.put("/api/v1/config",json=config).status_code == 200
        yield client


@pytest.fixture
def event():
    return dict(event_id="cam-01:F-001:42:20261206T120000Z",camera_id="cam-01",zone_id="F-001",type="no_stop",track_id=42,class_name="car",started_at="2026-12-06T11:58:00Z",detected_at="2026-12-06T12:00:00Z",ended_at=None,duration_sec=120,confidence=.91,bbox=[10,20,220,300],status="new")


def jpeg():
    out = io.BytesIO(); Image.new("RGB", (1280,720), "gray").save(out,"JPEG"); return out.getvalue()


def test_event_lifecycle_idempotency_and_persistence(tmp_path, config, event):
    app = create_app(tmp_path)
    with TestClient(app) as c:
        c.put("/api/v1/config",json=config)
        snap = c.post("/api/v1/ingest/snapshots",content=jpeg()).json()
        event["full_frame_path"] = snap["path"]
        assert c.post("/api/v1/ingest/events",json=event).status_code == 201
        assert c.patch("/api/v1/events/"+event["event_id"],json={"status":"confirmed"}).status_code == 200
        duplicate = c.post("/api/v1/ingest/events",json=event)
        assert duplicate.json()["created"] is False
        assert duplicate.json()["event"]["status"] == "confirmed"
        assert c.get("/api/v1/events").json()["total"] == 1
    with TestClient(create_app(tmp_path)) as c:
        assert c.get("/api/v1/events/"+event["event_id"]).json()["status"] == "confirmed"
        assert c.get("/media/"+snap["path"]).headers["content-type"] == "image/jpeg"
        assert len(c.get("/api/v1/config").json()["zones"]) == 3


@pytest.mark.parametrize("polygon",[
    [[0,0],[10,10],[0,10],[10,0]],
    [[0,0],[10,0],[10,0]],
    [[0,0],[1,1],[2,2]],
    [[0,0],[1300,0],[0,30]],
    [[-1,0],[10,0],[0,20]],
])
def test_invalid_polygons(client, config, polygon):
    config["zones"][0]["polygon"] = polygon
    assert client.put("/api/v1/config",json=config).status_code == 422


def test_config_revision_and_reference_dimensions(client, config):
    revision = client.get("/api/v1/config").headers["etag"]
    assert client.put("/api/v1/config",json=config,headers={"If-Match":revision}).status_code == 200
    assert client.put("/api/v1/config",json=config,headers={"If-Match":revision}).status_code == 409
    ref = client.post("/api/v1/reference-frame",content=jpeg()).json()
    config["reference_frame"]["image"] = ref["image"]
    config["reference_frame"]["width"] = 1000
    assert client.put("/api/v1/config",json=config).status_code == 422


@pytest.mark.parametrize("change",[
    {"zone_id":"missing"}, {"type":"overstay"}, {"bbox":[10,20,0,30]},
    {"started_at":"2026-12-06T12:01:00Z"}, {"detected_at":"2026-12-06T12:00:00"},
    {"full_frame_path":"../../parking.sqlite3"}, {"confidence":2},
    {"bbox":[10,20,1500,300]},
])
def test_invalid_events(client, event, change):
    event.update(change)
    assert client.post("/api/v1/ingest/events",json=event).status_code == 422
    assert client.get("/api/v1/events").json()["total"] == 0


def test_event_filters_and_pagination(client, event):
    for i in range(3):
        event["event_id"] = f"test-{i}"
        event["detected_at"] = f"2026-12-06T12:0{i}:00Z"
        assert client.post("/api/v1/ingest/events",json=event).status_code == 201
    client.patch("/api/v1/events/test-0",json={"status":"dismissed"})
    data = client.get("/api/v1/events",params={"from":"2026-12-06T17:01:00+05:00","to":"2026-12-06T12:02:00Z","limit":1,"offset":1}).json()
    assert data["total"] == 2
    assert data["items"][0]["event_id"] == "test-1"
    assert client.get("/api/v1/events?status=dismissed&type=no_stop").json()["total"] == 1
    assert client.get("/api/v1/events?from=2026-12-06T12:00:00").status_code == 422
    assert client.get("/api/v1/events/missing").status_code == 404


def test_websocket_and_occupancy(client, config, event):
    with client.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["type"] == "state"
        assert client.post("/api/v1/ingest/events",json=event).status_code == 201
        assert ws.receive_json()["type"] == "event"
        client.patch("/api/v1/events/"+event["event_id"],json={"status":"confirmed"})
        assert ws.receive_json()["data"]["status"] == "confirmed"
        occ = {"timestamp":"2026-12-06T12:00:00Z","video_time_sec":12.5,"video_name":"new_parking.mp4","zones":[{"zone_id":z["id"],"status":"free","track_ids":[]} for z in config["zones"]]}
        assert client.post("/api/v1/ingest/occupancy",json=occ).status_code == 200
        message = ws.receive_json()
        assert message["type"] == "occupancy"
        assert message["data"]["video_name"] == "new_parking.mp4"
        assert client.post("/api/v1/ingest/occupancy",json=occ).status_code == 409
        broken = deepcopy(occ); broken["zones"].pop()
        assert client.post("/api/v1/ingest/occupancy",json=broken).status_code == 422
        hb = dict(timestamp="2026-12-06T12:00:00Z",video_time_sec=12.5,video_name="new_parking.mp4",fps=25,latency_ms=12,status="ok")
        assert client.post("/api/v1/ingest/heartbeat",json=hb).status_code == 200
        message = ws.receive_json()
        assert message["type"] == "heartbeat"
        assert message["data"]["video_name"] == "new_parking.mp4"
        assert client.post("/api/v1/ingest/heartbeat",json=hb).status_code == 409
        client.put("/api/v1/config",json=config)
        assert ws.receive_json()["type"] == "config"
        assert client.get("/api/v1/state").json()["occupancy"] is None
    with client.websocket_connect("/ws/live") as ws:
        heartbeat = ws.receive_json()["data"]["heartbeat"]
        assert heartbeat["fps"] == 25
        assert heartbeat["video_name"] == "new_parking.mp4"


def test_uploads_and_private_files(client):
    assert client.post("/api/v1/ingest/snapshots",content=b"not an image").status_code == 422
    assert client.post("/api/v1/ingest/snapshots",content=b"x"*(12*1024*1024+1)).status_code == 413
    assert client.get("/media/reference/parking.sqlite3").status_code == 404
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_disabled_zone_and_class_metadata(client, config, event):
    config["zones"][1]["allowed_classes"] = ["bus"]
    client.put("/api/v1/config",json=config)
    # allowed_classes is a rule for the engine, not a reason to discard evidence.
    assert client.get("/api/v1/config").json()["zones"][1]["allowed_classes"] == ["bus"]
    config["zones"][1]["enabled"] = False
    client.put("/api/v1/config",json=config)
    event["event_id"] = "disabled-zone"
    assert client.post("/api/v1/ingest/events",json=event).status_code == 422
