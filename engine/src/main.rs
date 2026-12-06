mod config;

fn main() -> anyhow::Result<()> {
    let cfg = config::load_inference_config("../rust_dev/inference.yaml")?;
    println!("{:#?}", cfg);
    println!("Порог уверенности: {}", cfg.model.conf_threshold);
    Ok(())
}
