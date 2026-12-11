"""Wire contracts shared by REST, WebSocket and the ROI editor."""
import math
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")]
Point = tuple[float, float]
ClassName = Literal["car", "truck", "bus", "motorcycle"]
ZoneStatus = Literal["free", "occupied", "violation"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Timezone is required (for example 2026-12-06T12:00:00Z)")
    return value


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def on_segment(a, b, p):
    return abs(cross(a, b, p)) < 1e-8 and all(min(a[i], b[i])-1e-8 <= p[i] <= max(a[i], b[i])+1e-8 for i in (0, 1))


def intersects(a, b, c, d):
    return (cross(a,b,c)*cross(a,b,d) < 0 and cross(c,d,a)*cross(c,d,b) < 0) or any((on_segment(a,b,c), on_segment(a,b,d), on_segment(c,d,a), on_segment(c,d,b)))


class ReferenceFrame(Contract):
    width: int = Field(ge=1, le=8192)
    height: int = Field(ge=1, le=8192)
    image: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}\.jpg$")


class Zone(Contract):
    id: Identifier
    name: str = Field(min_length=1, max_length=100)
    type: Literal["parking", "no_stop", "exit"]
    polygon: list[Point] = Field(min_length=3, max_length=100)
    anchor: Literal["bottom_center"] = "bottom_center"
    min_overlap: float = Field(default=0.1, ge=0, le=1)
    max_duration_sec: float = Field(default=120, gt=0, le=604800)
    allowed_classes: list[ClassName] = Field(default_factory=list)
    enabled: bool = True

    @field_validator("polygon")
    @classmethod
    def valid_polygon(cls, points):
        if any(not math.isfinite(v) or v < 0 for p in points for v in p):
            raise ValueError("Polygon coordinates must be finite and nonnegative")
        if len(set(points)) != len(points):
            raise ValueError("Duplicate vertices")
        area = sum(p[0]*q[1]-q[0]*p[1] for p,q in zip(points, points[1:]+points[:1]))
        if abs(area) < 1:
            raise ValueError("Polygon has zero area")
        n = len(points)
        for i in range(n):
            for j in range(i+1, n):
                if j == i+1 or (i == 0 and j == n-1):
                    continue
                if intersects(points[i], points[(i+1)%n], points[j], points[(j+1)%n]):
                    raise ValueError("Polygon must not intersect itself")
        return points


class ROIConfig(Contract):
    schema_version: Literal["1.0"] = "1.0"
    camera_id: Literal["cam-01"] = "cam-01"
    reference_frame: ReferenceFrame
    zones: list[Zone] = Field(default_factory=list, max_length=200)

    @model_validator(mode="after")
    def valid_zones(self):
        if len({z.id for z in self.zones}) != len(self.zones):
            raise ValueError("Zone IDs must be unique")
        for z in self.zones:
            if any(x > self.reference_frame.width or y > self.reference_frame.height for x,y in z.polygon):
                raise ValueError("Polygon is outside the reference frame")
        return self


class Event(Contract):
    event_id: Identifier
    camera_id: Literal["cam-01"] = "cam-01"
    zone_id: Identifier
    type: Literal["no_stop", "overstay", "blocking_exit"]
    track_id: int = Field(ge=0)
    class_name: ClassName
    started_at: datetime
    detected_at: datetime
    ended_at: datetime | None = None
    duration_sec: float = Field(ge=0)
    confidence: float = Field(ge=0, le=1)
    bbox: tuple[float, float, float, float]
    full_frame_path: str | None = None
    crop_path: str | None = None
    status: Literal["new"] = "new"

    @field_validator("started_at", "detected_at", "ended_at")
    @classmethod
    def timezone(cls, v):
        return aware(v) if v else v

    @model_validator(mode="after")
    def ordered(self):
        if self.detected_at < self.started_at or (self.ended_at and self.ended_at < self.detected_at):
            raise ValueError("Event timestamps are out of order")
        x1,y1,x2,y2 = self.bbox
        if min(x1,y1) < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("bbox must be positive-area xyxy in original-frame pixels")
        return self


class EventPatch(Contract):
    status: Literal["new", "confirmed", "dismissed"]


class OccupancyZone(Contract):
    zone_id: Identifier
    status: ZoneStatus
    track_ids: list[Annotated[int, Field(ge=0)]] = Field(default_factory=list, max_length=1000)


class Occupancy(Contract):
    camera_id: Literal["cam-01"] = "cam-01"
    timestamp: datetime
    video_time_sec: float | None = Field(default=None, ge=0)
    video_name: str | None = Field(default=None, max_length=255, pattern=r"^[^/\\]+$")
    zones: list[OccupancyZone] = Field(max_length=200)

    @field_validator("timestamp")
    @classmethod
    def timezone(cls, v):
        return aware(v)

    @model_validator(mode="after")
    def unique(self):
        if len({z.zone_id for z in self.zones}) != len(self.zones):
            raise ValueError("Duplicate occupancy zones")
        return self


class Heartbeat(Contract):
    camera_id: Literal["cam-01"] = "cam-01"
    timestamp: datetime
    video_time_sec: float | None = Field(default=None, ge=0)
    video_name: str | None = Field(default=None, max_length=255, pattern=r"^[^/\\]+$")
    fps: float = Field(ge=0, le=10000)
    latency_ms: float = Field(ge=0)
    status: Literal["ok", "degraded", "error"] = "ok"

    @field_validator("timestamp")
    @classmethod
    def timezone(cls, v):
        return aware(v)
