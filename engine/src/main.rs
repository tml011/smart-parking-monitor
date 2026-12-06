mod config;
mod geometry;
mod preprocess;

fn main() -> anyhow::Result<()> {
    let cfg = config::load_inference_config("../rust_dev/inference.yaml")?;
    println!("{:#?}", cfg);
    println!("Порог уверенности: {}", cfg.model.conf_threshold);
    let manifest = config::load_manifest("../rust_dev/model_manifest_latest.json")?;
    println!("{:#?}", manifest);
    let roiconfig = config::load_roi_config("sample_roi.json")?;
    println!("{:#?}", roiconfig);
    let img = image::RgbImage::new(1280, 720);
    let (tensor, info) = preprocess::preprocess_rgb(&img, 640);
    println!("len = {}, info = {:?}", tensor.len(), info);
    Ok(())
}
