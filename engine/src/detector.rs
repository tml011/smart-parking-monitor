use anyhow::{Result, bail};
use ort::session::Session;
use ort::value::Tensor;

use crate::config::Manifest;
use crate::geometry::BBox;
use crate::preprocess::preprocess_rgb;

#[derive(Debug, Clone)]
pub struct Detection {
    pub class_id: usize,
    #[allow(dead_code)]
    pub source_class_id: i32,
    pub class_name: String,
    pub confidence: f32,
    pub bbox: BBox,
}

pub struct Detector {
    session: Session,
    manifest: Manifest,
    input_size: u32,
    conf_threshold: f32,
}

impl Detector {
    pub fn new(
        model_path: &str,
        manifest: Manifest,
        input_size: u32,
        conf_threshold: f32,
    ) -> Result<Self> {
        let env = ort::init().build()?;
        let session = Session::builder(&env)?.commit_from_file(model_path)?;
        Ok(Self {
            session,
            manifest,
            input_size,
            conf_threshold,
        })
    }

    pub fn detect(
        &mut self,
        img: &image::RgbImage,
        cross_class_iou: Option<f32>,
    ) -> Result<Vec<Detection>> {
        let (tensor_data, lb) = preprocess_rgb(img, self.input_size);
        let side = self.input_size as i64;
        let input_tensor = Tensor::from_array(([1_i64, 3, side, side], tensor_data))?;

        let outputs = self.session.run(ort::inputs!["images" => input_tensor])?;
        let (shape, data) = outputs["output0"].try_extract_tensor::<f32>()?;

        if shape.len() != 3 || shape[2] != 6 {
            bail!(
                "Неожиданная форма выхода output0: {:?} (ожидалось [1, N, 6])",
                shape
            );
        }

        let num_rows = shape[1] as usize;
        let mut detections = Vec::new();

        for i in 0..num_rows {
            let row = &data[i * 6..(i + 1) * 6];
            let score = row[4];
            if !score.is_finite() || score < self.conf_threshold {
                continue;
            }

            let source_class_id = row[5].round() as i32;
            let key = source_class_id.to_string();
            let Some(entry) = self.manifest.class_map.get(&key) else {
                if self.manifest.ignore_unmapped_classes {
                    continue;
                }
                continue;
            };

            let raw_box = BBox {
                x1: row[0],
                y1: row[1],
                x2: row[2],
                y2: row[3],
            };
            let bbox = lb.unletterbox(raw_box);
            if bbox.x2 <= bbox.x1 || bbox.y2 <= bbox.y1 {
                continue;
            }

            detections.push(Detection {
                class_id: entry.project_id,
                source_class_id,
                class_name: entry.name.clone(),
                confidence: score.clamp(0.0, 1.0),
                bbox,
            });
        }

        detections.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        if let Some(iou_thr) = cross_class_iou {
            detections = suppress_cross_class_duplicates(detections, iou_thr);
        }

        Ok(detections)
    }
}

fn suppress_cross_class_duplicates(detections: Vec<Detection>, iou_thr: f32) -> Vec<Detection> {
    let mut kept: Vec<Detection> = Vec::with_capacity(detections.len());
    for det in detections {
        let is_dup = kept.iter().any(|prev| {
            prev.class_id != det.class_id && prev.bbox.iou(&det.bbox) >= iou_thr
        });
        if !is_dup {
            kept.push(det);
        }
    }
    kept
}