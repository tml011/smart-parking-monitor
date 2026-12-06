#![allow(dead_code)]
use serde::Deserialize;
use anyhow::Result;
use std::collections::HashMap;

#[derive(Debug, Deserialize)]
pub struct InferenceConfig {
    pub model: ModelConfig,
}

#[derive(Debug, Deserialize)]
pub struct ModelConfig {
    pub path: String,
    pub class_map_file: String,
    pub input_size: [u32; 2],
    pub conf_threshold: f32,
    pub iou_threshold: f32,
}

pub fn load_inference_config(path: &str) -> Result<InferenceConfig> {
    let text = std::fs::read_to_string(path)?;
    let cfg: InferenceConfig = serde_yaml::from_str(&text)?;
    Ok(cfg)
}

#[derive(Debug, Deserialize)]
pub struct Manifest {
    pub class_map: HashMap<String, ClassEntry>,
    pub ignore_unmapped_classes: bool,
    pub input_size: [u32; 2],
}

#[derive(Debug, Deserialize)]
pub struct ClassEntry {
    pub project_id: usize,
    pub name: String,
}

pub fn load_manifest(path: &str) -> Result<Manifest> {
    let text = std::fs::read_to_string(path)?;
    let cfg: Manifest = serde_json::from_str(&text)?;
    Ok(cfg)
}

#[derive(Debug, Deserialize)]
pub struct ReferenceFrame {
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Deserialize)]
pub struct ZoneConfig {
    pub id: String,
    pub name: String,
    pub anchor: String,
    #[serde(rename = "type")]
    pub zone_type: String,
    pub polygon: Vec<[f32; 2]>,
    pub min_overlap: f32,
    pub max_duration_sec: Option<f64>,
    pub allowed_classes: Vec<String>,
    pub enabled: bool,
}
#[derive(Debug, Deserialize)]
pub struct RoiConfig {
    pub camera_id: String,
    pub reference_frame: ReferenceFrame,
    pub zones: Vec<ZoneConfig>,
}

pub fn load_roi_config(path: &str) -> Result<RoiConfig> {
    let text = std::fs::read_to_string(path)?;
    let cfg: RoiConfig = serde_json::from_str(&text)?;
    Ok(cfg)
}