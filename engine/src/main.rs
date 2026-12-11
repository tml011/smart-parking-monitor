mod client;
mod config;
mod detector;
mod geometry;
mod preprocess;
mod rules;
mod tracker;
mod video;

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use serde::Deserialize;

use crate::client::{BackendClient, OccupancyZonePayload};
use crate::detector::Detector;
use crate::geometry::BBox;
use crate::rules::RuleEngine;
use crate::tracker::IouTracker;
use crate::video::VideoReader;

#[derive(Parser, Debug)]
#[command(name = "smart-parking-engine")]
struct Args {
    /// Путь к inference.yaml
    #[arg(long, default_value = "../rust_dev/inference.yaml")]
    inference_config: String,

    /// Путь к локальному roi_config.json (фолбэк, если сервер недоступен)
    #[arg(long, default_value = "../roi_config.json")]
    roi: String,

    /// Видеофайл (MP4) или RTSP URL
    #[arg(long)]
    source: Option<String>,

    /// Частота выборки кадров из видео
    #[arg(long, default_value_t = 5.0)]
    fps: f32,

    /// Читать файл в реальном времени (-re в ffmpeg) для живого демо
    #[arg(long, default_value_t = false)]
    realtime: bool,

    /// URL бэкенда
    #[arg(long, default_value = "http://127.0.0.1:8000")]
    server: String,

    /// Не отправлять HTTP-запросы на бэкенд (только лог в консоль)
    #[arg(long, default_value_t = false)]
    no_send: bool,

    /// Порог IoU для подавления межклассовых дублей (0 — выключить)
    #[arg(long, default_value_t = 0.65)]
    cross_class_iou: f32,

    /// Режим проверки детектора на одном изображении
    #[arg(long)]
    check_image: Option<String>,

    /// Эталонный JSON для сравнения с --check-image
    #[arg(long)]
    check_golden: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GoldenFile {
    detections: Vec<GoldenDet>,
}

#[derive(Debug, Deserialize)]
struct GoldenDet {
    class_id: usize,
    class_name: String,
    confidence: f32,
    bbox_xyxy: [f32; 4],
}

fn main() -> Result<()> {
    let args = Args::parse();

    let inf_path = Path::new(&args.inference_config);
    let inf_dir = inf_path.parent().unwrap_or_else(|| Path::new("."));
    let inf_cfg = config::load_inference_config(&args.inference_config)?;

    let model_path = resolve_relative(inf_dir, &inf_cfg.model.path);
    let manifest_path = resolve_relative(inf_dir, &inf_cfg.model.class_map_file);
    let manifest = config::load_manifest(&manifest_path)?;

    let input_size = inf_cfg.model.input_size[0];
    let mut detector = Detector::new(
        &model_path,
        manifest,
        input_size,
        inf_cfg.model.conf_threshold,
    )?;

    if let Some(img_path) = &args.check_image {
        return run_golden_check(&mut detector, img_path, args.check_golden.as_deref());
    }

    let source = args
        .source
        .as_deref()
        .context("Укажите --source <видео/rtsp> или --check-image <картинка>")?;
    let video_name = if source.starts_with("rtsp://")
        || source.starts_with("http://")
        || source.starts_with("https://")
    {
        None
    } else {
        Path::new(source).file_name().and_then(|name| name.to_str())
    };

    let mut client = if args.no_send {
        None
    } else {
        Some(BackendClient::new(&args.server)?)
    };

    let mut roi = if let Some(cli) = client.as_mut() {
        match cli.fetch_config_if_changed() {
            Ok(Some(remote_roi)) => {
                println!("[config] загружен с сервера ({} зон)", remote_roi.zones.len());
                remote_roi
            }
            Ok(None) => config::load_roi_config(&args.roi)?,
            Err(e) => {
                eprintln!("[warn] не удалось взять конфиг с сервера ({e}), берём локальный {}", args.roi);
                config::load_roi_config(&args.roi)?
            }
        }
    } else {
        config::load_roi_config(&args.roi)?
    };

    let mut reader = VideoReader::open(source, args.fps, args.realtime)?;
    println!(
        "[video] открыт поток {} ({}x{} @ {} fps, realtime={})",
        source, reader.width, reader.height, args.fps, args.realtime
    );

    let max_missed = (args.fps * 2.0).round().max(3.0) as u32;
    let mut tracker = IouTracker::new(0.3, max_missed);
    let mut rules = RuleEngine::new(2.0);

    let cross_iou = if args.cross_class_iou > 0.0 {
        Some(args.cross_class_iou)
    } else {
        None
    };

    let mut frame_idx: u64 = 0;
    let mut last_occ_state: Option<Vec<OccupancyZonePayload>> = None;
    let mut last_occ_sent = Instant::now() - Duration::from_secs(10);
    let mut last_hb_sent = Instant::now() - Duration::from_secs(10);
    let mut last_cfg_poll = Instant::now();
    let mut fps_window_start = Instant::now();
    let mut fps_window_frames: u64 = 0;
    let mut latency_sum_ms: f64 = 0.0;

    while let Some(frame) = reader.next_frame()? {
        let t0 = Instant::now();
        let video_sec = (frame_idx as f64) / (args.fps.max(0.1) as f64);
        frame_idx += 1;

        // Проверка обновлений конфигурации зон раз в 3 секунды
        if let Some(cli) = client.as_mut()
            && last_cfg_poll.elapsed() >= Duration::from_secs(3)
        {
            last_cfg_poll = Instant::now();
            if let Ok(Some(new_roi)) = cli.fetch_config_if_changed() {
                println!("[config] обновлена конфигурация ({} зон), сброс состояния", new_roi.zones.len());
                roi = new_roi;
                tracker.reset();
                rules.reset();
                last_occ_state = None;
            }
        }

        let dets = detector.detect(&frame, cross_iou)?;
        let tracks = tracker.update(&dets);
        let (violations, occupancy) =
            rules.update(&roi, &tracks, reader.width, reader.height, video_sec);

        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;
        fps_window_frames += 1;
        latency_sum_ms += infer_ms;

        // Отправка новых нарушений
        for v in &violations {
            println!(
                "[VIOLATION t={:.1}s] zone={} type={} track={} class={} dur={:.1}s conf={:.2}",
                video_sec, v.zone_id, v.event_type, v.track_id, v.class_name, v.duration_sec, v.confidence
            );
            if let Some(cli) = client.as_mut()
            {
                cli.enqueue_violation(v.clone(), &frame);
            }
        }

        // Отправка occupancy при изменении или раз в 1.5с
        let occ_changed = last_occ_state.as_ref() != Some(&occupancy);
        if occ_changed || last_occ_sent.elapsed() >= Duration::from_millis(1500) {
            if occ_changed {
                let summary: Vec<String> = occupancy
                    .iter()
                    .map(|z| format!("{}:{}({:?})", z.zone_id, z.status, z.track_ids))
                    .collect();
                println!("[OCC t={:.1}s] {}", video_sec, summary.join(" | "));
            }
            if let Some(cli) = client.as_mut()
                && let Err(e) = cli.send_occupancy(&roi.camera_id, occupancy.clone(), video_sec, video_name)
            {
                eprintln!("[err] отправка occupancy: {e}");
            }
            last_occ_state = Some(occupancy);
            last_occ_sent = Instant::now();
        }

        // Отправка heartbeat раз в 3 секунды
        if last_hb_sent.elapsed() >= Duration::from_secs(3) {
            let elapsed = fps_window_start.elapsed().as_secs_f64().max(1e-3);
            let cur_fps = (fps_window_frames as f64) / elapsed;
            let avg_latency = if fps_window_frames > 0 {
                latency_sum_ms / (fps_window_frames as f64)
            } else {
                0.0
            };
            if let Some(cli) = client.as_mut() {
                cli.flush_pending_events();
            }
            if let Some(cli) = client.as_mut()
                && let Err(e) = cli.send_heartbeat(&roi.camera_id, cur_fps, avg_latency, "ok", video_sec, video_name)
            {
                eprintln!("[err] отправка heartbeat: {e}");
            }
            fps_window_start = Instant::now();
            fps_window_frames = 0;
            latency_sum_ms = 0.0;
            last_hb_sent = Instant::now();
        }
    }
    if let Some(cli) = client.as_mut() {
        cli.flush_pending_events();
    }

    println!("[video] поток завершён, обработано кадров: {frame_idx}");
    Ok(())
}

fn run_golden_check(
    detector: &mut Detector,
    img_path: &str,
    golden_path: Option<&str>,
) -> Result<()> {
    let img = image::open(img_path)
        .with_context(|| format!("Не удалось открыть {img_path}"))?
        .to_rgb8();

    let t0 = Instant::now();
    // Для сверки с эталоном межклассовую фильтрацию отключаем
    let dets = detector.detect(&img, None)?;
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Детекций: {} (инференс {:.1} мс, кадр {}x{})",
        dets.len(),
        ms,
        img.width(),
        img.height()
    );
    for (i, d) in dets.iter().enumerate() {
        println!(
            "  #{:02} {:<10} conf={:.4} bbox=[{:.1}, {:.1}, {:.1}, {:.1}]",
            i + 1,
            d.class_name,
            d.confidence,
            d.bbox.x1,
            d.bbox.y1,
            d.bbox.x2,
            d.bbox.y2
        );
    }

    if let Some(gp) = golden_path {
        let text = std::fs::read_to_string(gp)?;
        let golden: GoldenFile = serde_json::from_str(&text)?;
        let mut matched = 0usize;

        for g in &golden.detections {
            let gb = BBox {
                x1: g.bbox_xyxy[0],
                y1: g.bbox_xyxy[1],
                x2: g.bbox_xyxy[2],
                y2: g.bbox_xyxy[3],
            };
            let best = dets
                .iter()
                .filter(|d| d.class_id == g.class_id)
                .map(|d| (d, d.bbox.iou(&gb)))
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            match best {
                Some((d, iou)) if iou > 0.95 && (d.confidence - g.confidence).abs() < 0.02 => {
                    matched += 1;
                }
                Some((d, iou)) => {
                    println!(
                        "  [MISMATCH] golden {} {:.4} -> got {:.4}, iou={:.4}",
                        g.class_name, g.confidence, d.confidence, iou
                    );
                }
                None => {
                    println!("  [MISSING] golden {} {:.4}", g.class_name, g.confidence);
                }
            }
        }

        let count_diff = dets.len().abs_diff(golden.detections.len());
        println!(
            "Golden итог: совпало {}/{} (разница по числу детекций: {})",
            matched,
            golden.detections.len(),
            count_diff
        );
    }

    Ok(())
}

fn resolve_relative(base: &Path, raw: &str) -> String {
    let p = Path::new(raw);
    if p.is_absolute() {
        raw.to_string()
    } else {
        base.join(p).to_string_lossy().to_string()
    }
}