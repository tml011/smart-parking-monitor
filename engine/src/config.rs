use serde::Deserialize;
use anyhow::Result;

#[derive(Debug, Deserialize)]
pub struct InferenceConfig {
    pub model: ModelConfig,
}

#[derive(Deb    ug, Deserialize)]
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
