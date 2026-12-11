import io
import sys
from urllib.parse import urlsplit

from fastapi.testclient import TestClient

from backend import demo
from backend.app import create_app


def test_synthetic_producer(tmp_path, monkeypatch):
    with TestClient(create_app(tmp_path)) as client:
        def fake_open(req, timeout):
            path = urlsplit(req.full_url).path
            res = client.request(req.method, path, content=req.data, headers=dict(req.header_items()))
            assert res.status_code < 300, res.text
            return io.BytesIO(res.content)

        monkeypatch.setattr(demo, "urlopen", fake_open)
        monkeypatch.setattr(sys, "argv", ["demo"])
        demo.main()
        state = client.get("/api/v1/state").json()
        assert state["occupancy"]["video_time_sec"] >= 0
        assert state["heartbeat"]["video_time_sec"] >= 0
        assert len(state["config"]["zones"]) == 8
        parking = {z["id"] for z in state["config"]["zones"] if z["type"] == "parking"}
        assert sum(z["status"] == "free" for z in state["occupancy"]["zones"] if z["zone_id"] in parking) == 3
        assert sum(z["status"] == "violation" for z in state["occupancy"]["zones"]) == 3
        events = client.get("/api/v1/events").json()["items"]
        assert {e["type"] for e in events} == {"no_stop", "overstay", "blocking_exit"}
        for e in events:
            assert client.get("/media/"+e["crop_path"]).status_code == 200
            assert client.get("/media/"+e["full_frame_path"]).status_code == 200
