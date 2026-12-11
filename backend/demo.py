"""Synthetic integration producer, deliberately independent of the ML/Rust engine."""
import argparse
import io
import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description="Send synthetic zones, snapshots, events and occupancy to the local API")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--live", action="store_true", help="Continue heartbeat and occupancy every 2 seconds")
    parser.add_argument("--replace-config", action="store_true", help="Explicitly replace existing zones with demo zones")
    parser.add_argument("--video-duration", type=float, default=0.0, help="Loop video_time_sec every N seconds (0 = no loop)")
    args = parser.parse_args()
    started = time.monotonic()

    def request(method, path, value=None, raw=None):
        data = raw if raw is not None else json.dumps(value).encode() if value is not None else None
        req = Request(args.url.rstrip("/")+path, data=data, method=method,
                      headers={"Content-Type":"image/jpeg" if raw else "application/json"})
        try:
            with urlopen(req, timeout=10) as res:
                return json.load(res)
        except HTTPError as exc:
            raise SystemExit(f"API {exc.code}: {exc.read().decode()}") from exc

    state = request("GET", "/api/v1/state")
    if state["config"]["zones"] and not args.replace_config:
        raise SystemExit("Configuration already has zones. Use a separate PARKING_STORAGE directory or --replace-config for the demo.")
    image = Image.new("RGB", (1280,720), "#253b34")
    d = ImageDraw.Draw(image)
    d.text((40,32), "SYNTHETIC DEMO / NOT LIVE VIDEO", fill="#b5dbbf", font_size=26)
    d.rectangle((30,100,1250,600), fill="#40554b")
    zones = []
    for i in range(6):
        x = 70+i*185
        polygon = [[x,140],[x+150,140],[x+150,390],[x,390]]
        d.line([tuple(p) for p in polygon+[polygon[0]]],fill="#c3d4c7",width=3)
        d.text((x+50,400),f"P-{i+1:03}",fill="#dce7dc",font_size=20)
        zones.append(dict(id=f"P-{i+1:03}",name=f"Место {i+1}",type="parking",polygon=polygon,max_duration_sec=3600))
        if i in (1,2,4):
            color = {1:'#7a94af',2:'#d2b88a',4:'#bec8c2'}[i]
            d.rounded_rectangle((x+22,170,x+128,360),radius=22,fill=color)
            d.rectangle((x+34,200,x+116,235),fill='#263e37')
            d.rectangle((x+34,295,x+116,325),fill='#263e37')
    zones += [dict(id="F-001",name="Проезд",type="no_stop",polygon=[[70,460],[850,460],[850,580],[70,580]],max_duration_sec=120),
              dict(id="E-001",name="Выезд",type="exit",polygon=[[940,460],[1210,460],[1210,660],[940,660]],max_duration_sec=30)]
    d.rounded_rectangle((370,475,560,560),radius=18,fill='#98aabc')
    d.rounded_rectangle((1000,480,1120,640),radius=18,fill='#bd886d')
    d.text((70,625),"ACCESS LANE",fill='#b5c8bb',font_size=22)
    buffer = io.BytesIO(); image.save(buffer,"JPEG")
    raw = buffer.getvalue()
    ref = request("POST","/api/v1/reference-frame",raw=raw)
    cfg = {"schema_version":"1.0","camera_id":"cam-01", "reference_frame":{k:ref[k] for k in ("width","height","image")},
           "zones":[dict(anchor="bottom_center",min_overlap=.1,allowed_classes=[],enabled=True,**z) for z in zones]}
    request("PUT","/api/v1/config",cfg)
    snapshot = request("POST","/api/v1/ingest/snapshots",raw=raw)
    stamp = datetime.now(timezone.utc)
    for zone, typ, seconds, track, bbox in [("F-001","no_stop",125,42,[370,475,560,560]),("P-003","overstay",3620,43,[462,170,568,360]),("E-001","blocking_exit",35,44,[1000,480,1120,640])]:
        crop = image.crop(tuple(bbox)); out = io.BytesIO(); crop.save(out,"JPEG")
        crop_path = request("POST","/api/v1/ingest/snapshots",raw=out.getvalue())["path"]
        request("POST","/api/v1/ingest/events",dict(event_id=f"demo:{zone}:{uuid.uuid4().hex[:12]}",camera_id="cam-01",zone_id=zone,type=typ,track_id=track,class_name="car",started_at=(stamp-timedelta(seconds=seconds)).isoformat(),detected_at=stamp.isoformat(),ended_at=None,duration_sec=seconds,confidence=.93,bbox=bbox,full_frame_path=snapshot["path"],crop_path=crop_path,status="new"))
    print(f"Synthetic demo ready: {args.url}. Three violation events have been saved.")
    occupied = {"P-002": [41],"P-003":[43],"P-005":[45],"F-001":[42],"E-001":[44]}
    try:
        while True:
            timestamp = datetime.now(timezone.utc).isoformat()
            elapsed = time.monotonic() - started
            video_time = elapsed % args.video_duration if args.video_duration > 0 else elapsed
            request("POST","/api/v1/ingest/heartbeat",dict(camera_id="cam-01",timestamp=timestamp,video_time_sec=video_time,fps=25.0,latency_ms=18.4,status="ok"))
            request("POST","/api/v1/ingest/occupancy",dict(camera_id="cam-01",timestamp=timestamp,video_time_sec=video_time,zones=[dict(zone_id=z["id"],status="violation" if z["id"] in ("P-003","F-001","E-001") else "occupied" if z["id"] in occupied else "free",track_ids=occupied.get(z["id"],[])) for z in zones]))
            if not args.live:
                break
            time.sleep(2)
    except KeyboardInterrupt:
        print("Demo producer stopped. Saved data remain available.")


if __name__ == "__main__":
    main()
