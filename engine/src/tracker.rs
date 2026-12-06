use crate::detector::Detection;
use crate::geometry::BBox;

#[derive(Debug, Clone)]
pub struct Track {
    pub id: u64,
    pub class_name: String,
    pub confidence: f32,
    pub bbox: BBox,
    pub missed_frames: u32,
    pub hits: u32,
}

pub struct IouTracker {
    next_id: u64,
    iou_threshold: f32,
    max_missed: u32,
    tracks: Vec<Track>,
}

impl IouTracker {
    pub fn new(iou_threshold: f32, max_missed: u32) -> Self {
        Self {
            next_id: 1,
            iou_threshold,
            max_missed,
            tracks: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.tracks.clear();
    }

    pub fn update(&mut self, detections: &[Detection]) -> Vec<Track> {
        let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
        for (ti, tr) in self.tracks.iter().enumerate() {
            for (di, det) in detections.iter().enumerate() {
                let iou = tr.bbox.iou(&det.bbox);
                if iou >= self.iou_threshold {
                    pairs.push((ti, di, iou));
                }
            }
        }

        pairs.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

        let mut matched_tracks = vec![false; self.tracks.len()];
        let mut matched_dets = vec![false; detections.len()];

        for (ti, di, _) in pairs {
            if matched_tracks[ti] || matched_dets[di] {
                continue;
            }
            matched_tracks[ti] = true;
            matched_dets[di] = true;

            let det = &detections[di];
            let tr = &mut self.tracks[ti];
            tr.bbox = det.bbox;
            tr.confidence = det.confidence;
            tr.class_name = det.class_name.clone();
            tr.missed_frames = 0;
            tr.hits += 1;
        }

        for (ti, tr) in self.tracks.iter_mut().enumerate() {
            if !matched_tracks[ti] {
                tr.missed_frames += 1;
            }
        }

        self.tracks.retain(|tr| tr.missed_frames <= self.max_missed);

        for (di, det) in detections.iter().enumerate() {
            if !matched_dets[di] {
                let id = self.next_id;
                self.next_id += 1;
                self.tracks.push(Track {
                    id,
                    class_name: det.class_name.clone(),
                    confidence: det.confidence,
                    bbox: det.bbox,
                    missed_frames: 0,
                    hits: 1,
                });
            }
        }

        self.tracks
            .iter()
            .filter(|tr| tr.missed_frames == 0)
            .cloned()
            .collect()
    }
}