use std::collections::VecDeque;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use chrono::{DateTime, SecondsFormat, Utc};
use image::codecs::jpeg::JpegEncoder;
use serde::{Deserialize, Serialize};

use crate::config::RoiConfig;
use crate::geometry::BBox;
use crate::rules::TriggeredViolation;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OccupancyZonePayload {
    pub zone_id: String,
    pub status: String,
    pub track_ids: Vec<u64>,
}

#[derive(Debug, Serialize)]
struct OccupancyPayload {
    camera_id: String,
    timestamp: String,
    video_time_sec: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    video_name: Option<String>,
    zones: Vec<OccupancyZonePayload>,
}

#[derive(Debug, Serialize)]
struct HeartbeatPayload {
    camera_id: String,
    timestamp: String,
    video_time_sec: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    video_name: Option<String>,
    fps: f64,
    latency_ms: f64,
    status: String,
}

#[derive(Debug, Serialize)]
struct EventPayload {
    event_id: String,
    camera_id: String,
    zone_id: String,
    #[serde(rename = "type")]
    event_type: String,
    track_id: u64,
    class_name: String,
    started_at: String,
    detected_at: String,
    ended_at: Option<String>,
    duration_sec: f64,
    confidence: f32,
    bbox: [f32; 4],
    full_frame_path: Option<String>,
    crop_path: Option<String>,
    status: String,
}

#[derive(Debug, Deserialize)]
struct SnapshotResponse {
    path: String,
}

struct PendingEvent {
    violation: TriggeredViolation,
    full_frame_jpeg: Option<Vec<u8>>,
    crop_jpeg: Option<Vec<u8>>,
    full_frame_path: Option<String>,
    crop_path: Option<String>,
}

enum DeliveryError {
    Retryable(String),
    Permanent(String),
}

pub struct BackendClient {
    http: reqwest::blocking::Client,
    base_url: String,
    last_etag: Option<String>,
    last_occ_ts: Option<DateTime<Utc>>,
    last_hb_ts: Option<DateTime<Utc>>,
    pending_events: VecDeque<PendingEvent>,
}

impl BackendClient {
    pub fn new(base_url: &str) -> Result<Self> {
        let http = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()?;
        Ok(Self {
            http,
            base_url: base_url.trim_end_matches('/').to_string(),
            last_etag: None,
            last_occ_ts: None,
            last_hb_ts: None,
            pending_events: VecDeque::new(),
        })
    }

    pub fn fetch_config_if_changed(&mut self) -> Result<Option<RoiConfig>> {
        let url = format!("{}/api/v1/config", self.base_url);
        let resp = self.http.get(&url).send()?;
        if !resp.status().is_success() {
            bail!("GET /api/v1/config вернул {}", resp.status());
        }

        let etag = resp
            .headers()
            .get(reqwest::header::ETAG)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string());

        if etag.is_some() && etag == self.last_etag {
            return Ok(None);
        }

        let cfg: RoiConfig = resp.json().context("Ошибка парсинга ROI из /api/v1/config")?;
        self.last_etag = etag;
        Ok(Some(cfg))
    }

    pub fn enqueue_violation(&mut self, violation: TriggeredViolation, frame: &image::RgbImage) {
        let full_frame_jpeg = encode_jpeg(frame, 85).ok();
        let crop_img = crop_vehicle(frame, violation.orig_bbox);
        let crop_jpeg = encode_jpeg(&crop_img, 85).ok();

        if self.pending_events.len() >= 100 {
            self.pending_events.pop_front();
        }
        self.pending_events.push_back(PendingEvent {
            violation,
            full_frame_jpeg,
            crop_jpeg,
            full_frame_path: None,
            crop_path: None,
        });
        self.flush_pending_events();
    }

    pub fn flush_pending_events(&mut self) {
        loop {
            let outcome = {
                let Some(front) = self.pending_events.front_mut() else {
                    break;
                };
                deliver_pending(&self.http, &self.base_url, front)
            };

            match outcome {
                Ok(()) => {
                    if let Some(done) = self.pending_events.pop_front() {
                        println!("[sent] событие {}", done.violation.event_id);
                    }
                }
                Err(DeliveryError::Permanent(msg)) => {
                    if let Some(bad) = self.pending_events.pop_front() {
                        eprintln!("[err] событие {} отклонено сервером: {msg}", bad.violation.event_id);
                    }
                }
                Err(DeliveryError::Retryable(msg)) => {
                    if let Some(front) = self.pending_events.front() {
                        eprintln!(
                            "[retry] событие {} отложено (в очереди {}): {msg}",
                            front.violation.event_id,
                            self.pending_events.len()
                        );
                    }
                    break;
                }
            }
        }
    }

    pub fn send_occupancy(
        &mut self,
        camera_id: &str,
        zones: Vec<OccupancyZonePayload>,
        video_time_sec: f64,
        video_name: Option<&str>,
    ) -> Result<()> {
        let ts = next_monotonic_ts(&mut self.last_occ_ts);
        let payload = OccupancyPayload {
            camera_id: camera_id.to_string(),
            timestamp: fmt_utc(ts),
            video_time_sec: video_time_sec.max(0.0),
            video_name: video_name.map(str::to_string),
            zones,
        };
        let url = format!("{}/api/v1/ingest/occupancy", self.base_url);
        let resp = self.http.post(&url).json(&payload).send()?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().unwrap_or_default();
            bail!("POST /api/v1/ingest/occupancy -> {status}: {text}");
        }
        Ok(())
    }

    pub fn send_heartbeat(
        &mut self,
        camera_id: &str,
        fps: f64,
        latency_ms: f64,
        status: &str,
        video_time_sec: f64,
        video_name: Option<&str>,
    ) -> Result<()> {
        let ts = next_monotonic_ts(&mut self.last_hb_ts);
        let payload = HeartbeatPayload {
            camera_id: camera_id.to_string(),
            timestamp: fmt_utc(ts),
            video_time_sec: video_time_sec.max(0.0),
            video_name: video_name.map(str::to_string),
            fps: fps.clamp(0.0, 10000.0),
            latency_ms: latency_ms.max(0.0),
            status: status.to_string(),
        };
        let url = format!("{}/api/v1/ingest/heartbeat", self.base_url);
        let resp = self.http.post(&url).json(&payload).send()?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().unwrap_or_default();
            bail!("POST /api/v1/ingest/heartbeat -> {status}: {text}");
        }
        Ok(())
    }
}

fn deliver_pending(
    http: &reqwest::blocking::Client,
    base_url: &str,
    item: &mut PendingEvent,
) -> std::result::Result<(), DeliveryError> {
    if item.full_frame_path.is_none() {
        if let Some(bytes) = item.full_frame_jpeg.as_deref() {
            match upload_jpeg_bytes(http, base_url, bytes) {
                Ok(path) => {
                    item.full_frame_path = Some(path);
                    item.full_frame_jpeg = None;
                }
                Err(DeliveryError::Retryable(e)) => return Err(DeliveryError::Retryable(e)),
                Err(DeliveryError::Permanent(e)) => {
                    eprintln!("[warn] full_frame отклонён: {e}");
                    item.full_frame_jpeg = None;
                }
            }
        }
    }

    if item.crop_path.is_none() {
        if let Some(bytes) = item.crop_jpeg.as_deref() {
            match upload_jpeg_bytes(http, base_url, bytes) {
                Ok(path) => {
                    item.crop_path = Some(path);
                    item.crop_jpeg = None;
                }
                Err(DeliveryError::Retryable(e)) => return Err(DeliveryError::Retryable(e)),
                Err(DeliveryError::Permanent(e)) => {
                    eprintln!("[warn] crop отклонён: {e}");
                    item.crop_jpeg = None;
                }
            }
        }
    }

    let v = &item.violation;
    let payload = EventPayload {
        event_id: v.event_id.clone(),
        camera_id: v.camera_id.clone(),
        zone_id: v.zone_id.clone(),
        event_type: v.event_type.clone(),
        track_id: v.track_id,
        class_name: v.class_name.clone(),
        started_at: fmt_utc(v.started_at),
        detected_at: fmt_utc(v.detected_at),
        ended_at: None,
        duration_sec: (v.duration_sec * 100.0).round() / 100.0,
        confidence: v.confidence.clamp(0.0, 1.0),
        bbox: [v.ref_bbox.x1, v.ref_bbox.y1, v.ref_bbox.x2, v.ref_bbox.y2],
        full_frame_path: item.full_frame_path.clone(),
        crop_path: item.crop_path.clone(),
        status: "new".to_string(),
    };

    let url = format!("{base_url}/api/v1/ingest/events");
    let resp = http
        .post(&url)
        .json(&payload)
        .send()
        .map_err(|e| DeliveryError::Retryable(e.to_string()))?;

    if resp.status().is_success() {
        Ok(())
    } else {
        let status = resp.status();
        let text = resp.text().unwrap_or_default();
        let msg = format!("POST /api/v1/ingest/events -> {status}: {text}");
        if status.is_client_error() {
            Err(DeliveryError::Permanent(msg))
        } else {
            Err(DeliveryError::Retryable(msg))
        }
    }
}

fn upload_jpeg_bytes(
    http: &reqwest::blocking::Client,
    base_url: &str,
    bytes: &[u8],
) -> std::result::Result<String, DeliveryError> {
    let url = format!("{base_url}/api/v1/ingest/snapshots");
    let resp = http
        .post(&url)
        .header(reqwest::header::CONTENT_TYPE, "image/jpeg")
        .body(bytes.to_vec())
        .send()
        .map_err(|e| DeliveryError::Retryable(e.to_string()))?;

    if resp.status().is_success() {
        let parsed: SnapshotResponse = resp
            .json()
            .map_err(|e| DeliveryError::Permanent(e.to_string()))?;
        Ok(parsed.path)
    } else {
        let status = resp.status();
        let text = resp.text().unwrap_or_default();
        let msg = format!("POST /api/v1/ingest/snapshots -> {status}: {text}");
        if status.is_client_error() {
            Err(DeliveryError::Permanent(msg))
        } else {
            Err(DeliveryError::Retryable(msg))
        }
    }
}

fn next_monotonic_ts(last: &mut Option<DateTime<Utc>>) -> DateTime<Utc> {
    let now = Utc::now();
    let ts = match *last {
        Some(prev) if now <= prev => prev + chrono::Duration::milliseconds(1),
        _ => now,
    };
    *last = Some(ts);
    ts
}

fn fmt_utc(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(SecondsFormat::Millis, true)
}

fn encode_jpeg(img: &image::RgbImage, quality: u8) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let mut encoder = JpegEncoder::new_with_quality(&mut buf, quality);
    encoder.encode(
        img.as_raw(),
        img.width(),
        img.height(),
        image::ExtendedColorType::Rgb8,
    )?;
    Ok(buf)
}

fn crop_vehicle(frame: &image::RgbImage, bbox: BBox) -> image::RgbImage {
    let fw = frame.width() as f32;
    let fh = frame.height() as f32;
    let pad_x = (bbox.x2 - bbox.x1) * 0.1;
    let pad_y = (bbox.y2 - bbox.y1) * 0.1;

    let x1 = (bbox.x1 - pad_x).clamp(0.0, (fw - 1.0).max(0.0)).floor() as u32;
    let y1 = (bbox.y1 - pad_y).clamp(0.0, (fh - 1.0).max(0.0)).floor() as u32;
    let x2 = (bbox.x2 + pad_x).clamp(1.0, fw).ceil() as u32;
    let y2 = (bbox.y2 + pad_y).clamp(1.0, fh).ceil() as u32;

    let w = x2.saturating_sub(x1).max(1).min(frame.width() - x1);
    let h = y2.saturating_sub(y1).max(1).min(frame.height() - y1);

    image::imageops::crop_imm(frame, x1, y1, w, h).to_image()
}