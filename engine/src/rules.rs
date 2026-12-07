use std::collections::HashMap;

use chrono::{DateTime, Duration, Utc};

use crate::client::OccupancyZonePayload;
use crate::config::{RoiConfig, ZoneConfig};
use crate::geometry::{BBox, point_in_polygon};
use crate::tracker::Track;

#[derive(Debug, Clone)]
pub struct TriggeredViolation {
    pub event_id: String,
    pub camera_id: String,
    pub zone_id: String,
    pub event_type: String,
    pub track_id: u64,
    pub class_name: String,
    pub started_at: DateTime<Utc>,
    pub detected_at: DateTime<Utc>,
    pub duration_sec: f64,
    pub confidence: f32,
    pub ref_bbox: BBox,
    pub orig_bbox: BBox,
}

#[derive(Debug, Clone)]
struct StayState {
    first_seen_sec: f64,
    last_seen_sec: f64,
    violated: bool,
}

pub struct RuleEngine {
    grace_sec: f64,
    stays: HashMap<(String, u64), StayState>,
}

impl RuleEngine {
    pub fn new(grace_sec: f64) -> Self {
        Self {
            grace_sec,
            stays: HashMap::new(),
        }
    }

    pub fn reset(&mut self) {
        self.stays.clear();
    }

    pub fn update(
        &mut self,
        roi: &RoiConfig,
        tracks: &[Track],
        frame_w: u32,
        frame_h: u32,
        now_sec: f64,
    ) -> (Vec<TriggeredViolation>, Vec<OccupancyZonePayload>) {
        let ref_w = roi.reference_frame.width as f32;
        let ref_h = roi.reference_frame.height as f32;
        let scale_x = ref_w / (frame_w.max(1) as f32);
        let scale_y = ref_h / (frame_h.max(1) as f32);

        let mut new_violations = Vec::new();
        let now_utc = Utc::now();

        for zone in roi.zones.iter().filter(|z| z.enabled) {
            let max_dur = zone.max_duration_sec.unwrap_or(120.0);

            for track in tracks {
                if !zone.allowed_classes.is_empty()
                    && !zone.allowed_classes.iter().any(|c| c == &track.class_name)
                {
                    continue;
                }

                let ref_bbox = scale_and_clamp_bbox(track.bbox, scale_x, scale_y, ref_w, ref_h);
                if !is_in_zone(ref_bbox, zone) {
                    continue;
                }

                let key = (zone.id.clone(), track.id);
                let state = self.stays.entry(key).or_insert(StayState {
                    first_seen_sec: now_sec,
                    last_seen_sec: now_sec,
                    violated: false,
                });
                state.last_seen_sec = now_sec;

                let duration_sec = (now_sec - state.first_seen_sec).max(0.0);
                if !state.violated && duration_sec >= max_dur {
                    state.violated = true;
                    let event_type = match zone.zone_type.as_str() {
                        "parking" => "overstay",
                        "no_stop" => "no_stop",
                        "exit" => "blocking_exit",
                        _ => continue,
                    };

                    let dur_ms = (duration_sec * 1000.0).round() as i64;
                    let started_at = now_utc - Duration::milliseconds(dur_ms);
                    let event_id = format!(
                        "evt-{}-{}-{}",
                        sanitize_id(&zone.id),
                        track.id,
                        now_utc.timestamp_millis()
                    );

                    new_violations.push(TriggeredViolation {
                        event_id,
                        camera_id: roi.camera_id.clone(),
                        zone_id: zone.id.clone(),
                        event_type: event_type.to_string(),
                        track_id: track.id,
                        class_name: track.class_name.clone(),
                        started_at,
                        detected_at: now_utc,
                        duration_sec,
                        confidence: track.confidence.clamp(0.0, 1.0),
                        ref_bbox,
                        orig_bbox: track.bbox,
                    });
                }
            }
        }

        // Убираем записи по машинам, которые давно покинули зону
        self.stays
            .retain(|_, st| (now_sec - st.last_seen_sec) <= self.grace_sec);

        // Полный снимок всех включённых зон
        let mut occupancy = Vec::new();
        for zone in roi.zones.iter().filter(|z| z.enabled) {
            let mut track_ids: Vec<u64> = Vec::new();
            let mut has_violation = false;

            for ((z_id, t_id), st) in &self.stays {
                if z_id == &zone.id {
                    track_ids.push(*t_id);
                    if st.violated {
                        has_violation = true;
                    }
                }
            }

            track_ids.sort_unstable();
            let status = if has_violation {
                "violation"
            } else if !track_ids.is_empty() {
                "occupied"
            } else {
                "free"
            };

            occupancy.push(OccupancyZonePayload {
                zone_id: zone.id.clone(),
                status: status.to_string(),
                track_ids,
            });
        }

        (new_violations, occupancy)
    }
}

fn is_in_zone(ref_bbox: BBox, zone: &ZoneConfig) -> bool {
    let anchor = ref_bbox.bottom_center();
    if !point_in_polygon(anchor, &zone.polygon) {
        return false;
    }
    if zone.min_overlap <= 0.0 {
        return true;
    }
    let poly_aabb = polygon_aabb(&zone.polygon);
    let ix1 = ref_bbox.x1.max(poly_aabb.x1);
    let iy1 = ref_bbox.y1.max(poly_aabb.y1);
    let ix2 = ref_bbox.x2.min(poly_aabb.x2);
    let iy2 = ref_bbox.y2.min(poly_aabb.y2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let area = ref_bbox.area();
    if area <= 0.0 {
        false
    } else {
        (inter / area) >= zone.min_overlap
    }
}

fn polygon_aabb(poly: &[[f32; 2]]) -> BBox {
    let mut x1 = f32::INFINITY;
    let mut y1 = f32::INFINITY;
    let mut x2 = f32::NEG_INFINITY;
    let mut y2 = f32::NEG_INFINITY;
    for &[x, y] in poly {
        x1 = x1.min(x);
        y1 = y1.min(y);
        x2 = x2.max(x);
        y2 = y2.max(y);
    }
    BBox { x1, y1, x2, y2 }
}

fn scale_and_clamp_bbox(b: BBox, sx: f32, sy: f32, ref_w: f32, ref_h: f32) -> BBox {
    let mut x1 = (b.x1 * sx).clamp(0.0, ref_w);
    let mut y1 = (b.y1 * sy).clamp(0.0, ref_h);
    let mut x2 = (b.x2 * sx).clamp(0.0, ref_w);
    let mut y2 = (b.y2 * sy).clamp(0.0, ref_h);

    if x2 <= x1 {
        if x1 >= ref_w - 1.0 {
            x1 = (ref_w - 1.0).max(0.0);
            x2 = ref_w;
        } else {
            x2 = (x1 + 1.0).min(ref_w);
        }
    }
    if y2 <= y1 {
        if y1 >= ref_h - 1.0 {
            y1 = (ref_h - 1.0).max(0.0);
            y2 = ref_h;
        } else {
            y2 = (y1 + 1.0).min(ref_h);
        }
    }

    BBox { x1, y1, x2, y2 }
}

fn sanitize_id(raw: &str) -> String {
    let s: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '-'))
        .collect();
    if s.is_empty() { "zone".to_string() } else { s }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ReferenceFrame;

    fn make_zone(id: &str, zone_type: &str, x1: f32, y1: f32, x2: f32, y2: f32, max_dur: f64) -> ZoneConfig {
        ZoneConfig {
            id: id.to_string(),
            name: id.to_string(),
            anchor: "bottom_center".to_string(),
            zone_type: zone_type.to_string(),
            polygon: vec![[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            min_overlap: 0.1,
            max_duration_sec: Some(max_dur),
            allowed_classes: vec![],
            enabled: true,
        }
    }

    fn make_track(id: u64, x1: f32, y1: f32, x2: f32, y2: f32) -> Track {
        Track {
            id,
            class_name: "car".to_string(),
            confidence: 0.9,
            bbox: BBox { x1, y1, x2, y2 },
            missed_frames: 0,
            hits: 5,
        }
    }

    fn test_roi() -> RoiConfig {
        RoiConfig {
            camera_id: "cam-01".to_string(),
            reference_frame: ReferenceFrame { width: 640, height: 360 },
            zones: vec![
                make_zone("P-001", "parking", 10.0, 100.0, 110.0, 200.0, 15.0),
                make_zone("F-001", "no_stop", 200.0, 100.0, 320.0, 200.0, 10.0),
                make_zone("E-001", "exit", 400.0, 100.0, 520.0, 200.0, 10.0),
            ],
        }
    }

    #[test]
    fn triggers_all_three_violation_types() {
        let roi = test_roi();
        let mut engine = RuleEngine::new(2.0);
        let tracks = vec![
            make_track(1, 20.0, 110.0, 100.0, 190.0),   // в P-001 (parking)
            make_track(2, 210.0, 110.0, 310.0, 190.0),  // в F-001 (no_stop)
            make_track(3, 410.0, 110.0, 510.0, 190.0),  // в E-001 (exit)
        ];

        // t = 0с: все зоны заняты, нарушений ещё нет
        let (v0, occ0) = engine.update(&roi, &tracks, 640, 360, 0.0);
        assert!(v0.is_empty());
        assert!(occ0.iter().all(|z| z.status == "occupied"));

        // t = 10с: срабатывают no_stop и blocking_exit, overstay ещё рано
        let (v10, _) = engine.update(&roi, &tracks, 640, 360, 10.0);
        let types10: Vec<&str> = v10.iter().map(|v| v.event_type.as_str()).collect();
        assert!(types10.contains(&"no_stop"));
        assert!(types10.contains(&"blocking_exit"));
        assert!(!types10.contains(&"overstay"));

        // t = 15с: срабатывает overstay, дублей по F-001 и E-001 нет
        let (v15, occ15) = engine.update(&roi, &tracks, 640, 360, 15.0);
        assert_eq!(v15.len(), 1);
        assert_eq!(v15[0].event_type, "overstay");
        assert!(occ15.iter().all(|z| z.status == "violation"));
    }

    #[test]
    fn transit_through_no_stop_does_not_trigger_violation() {
        let roi = test_roi();
        let mut engine = RuleEngine::new(2.0);
        let in_driveway = vec![make_track(10, 210.0, 110.0, 310.0, 190.0)];

        let (v1, _) = engine.update(&roi, &in_driveway, 640, 360, 0.0);
        let (v2, _) = engine.update(&roi, &in_driveway, 640, 360, 5.0); // меньше лимита 10с
        let (v3, occ3) = engine.update(&roi, &[], 640, 360, 8.0);       // машина уехала (> grace_sec)

        assert!(v1.is_empty() && v2.is_empty() && v3.is_empty());
        let f001 = occ3.iter().find(|z| z.zone_id == "F-001").unwrap();
        assert_eq!(f001.status, "free");
    }
}