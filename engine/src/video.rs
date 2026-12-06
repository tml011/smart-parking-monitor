use std::collections::VecDeque;
use std::io::{ErrorKind, Read};
use std::process::{Child, ChildStdout, Command, Stdio};

use anyhow::{Context, Result, bail};

pub struct VideoReader {
    child: Child,
    stdout: ChildStdout,
    pub width: u32,
    pub height: u32,
    frame_bytes: usize,
    ring: VecDeque<image::RgbImage>,
    ring_cap: usize,
}

impl VideoReader {
    pub fn open(source: &str, target_fps: f32, realtime: bool) -> Result<Self> {
        let (width, height) = probe_dimensions(source)?;
        let frame_bytes = (width as usize) * (height as usize) * 3;

        let mut cmd = Command::new("ffmpeg");
        cmd.arg("-hide_banner").arg("-loglevel").arg("error");

        if realtime && !source.starts_with("rtsp://") {
            cmd.arg("-re");
        }
        if source.starts_with("rtsp://") {
            cmd.args(["-rtsp_transport", "tcp"]);
        }

        cmd.arg("-i")
            .arg(source)
            .args(["-vf", &format!("fps={target_fps}")])
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());

        let mut child = cmd.spawn().context("Не удалось запустить ffmpeg")?;
        let stdout = child
            .stdout
            .take()
            .context("Не удалось открыть stdout ffmpeg")?;

        Ok(Self {
            child,
            stdout,
            width,
            height,
            frame_bytes,
            ring: VecDeque::with_capacity(4),
            ring_cap: 4,
        })
    }

    pub fn next_frame(&mut self) -> Result<Option<image::RgbImage>> {
        let mut buf = vec![0u8; self.frame_bytes];
        match self.stdout.read_exact(&mut buf) {
            Ok(()) => {
                let img = image::RgbImage::from_raw(self.width, self.height, buf)
                    .context("Ошибка сборки RgbImage из сырого кадра")?;
                if self.ring.len() == self.ring_cap {
                    self.ring.pop_front();
                }
                self.ring.push_back(img.clone());
                Ok(Some(img))
            }
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(e.into()),
        }
    }
}

impl Drop for VideoReader {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn probe_dimensions(source: &str) -> Result<(u32, u32)> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=s=x:p=0",
            source,
        ])
        .output()
        .context("Не удалось запустить ffprobe")?;

    if !out.status.success() {
        bail!(
            "ffprobe завершился с ошибкой: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next().unwrap_or("").trim();
    let Some((w_str, h_str)) = line.split_once('x') else {
        bail!("Не удалось распарсить разрешение из ffprobe: {:?}", line);
    };
    let w: u32 = w_str.trim().parse().context("Некорректная ширина видео")?;
    let h: u32 = h_str.trim().parse().context("Некорректная высота видео")?;
    Ok((w, h))
}