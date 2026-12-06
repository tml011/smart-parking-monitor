use crate::geometry::BBox;

#[derive(Debug, Clone, Copy)]
pub struct LetterboxInfo {
    pub scale: f32,
    pub left: f32,
    pub top: f32,
    pub orig_w: f32,
    pub orig_h: f32,
}

impl LetterboxInfo {
    pub fn unletterbox(&self, b: BBox) -> BBox {
        let x1 = ((b.x1 - self.left) / self.scale).clamp(0.0, self.orig_w);
        let y1 = ((b.y1 - self.top) / self.scale).clamp(0.0, self.orig_h);
        let x2 = ((b.x2 - self.left) / self.scale).clamp(0.0, self.orig_w);
        let y2 = ((b.y2 - self.top) / self.scale).clamp(0.0, self.orig_h);
        BBox { x1, y1, x2, y2 }
    }
}

pub fn preprocess_rgb(img: &image::RgbImage, target_size: u32) -> (Vec<f32>, LetterboxInfo) {
    let (w, h) = img.dimensions();
    let orig_w = w as f32;
    let orig_h = h as f32;

    let target_f = target_size as f32;
    let scale = (target_f / orig_w).min(target_f / orig_h);
    let new_w = (orig_w * scale).round() as u32;
    let new_h = (orig_h * scale).round() as u32;

    let dw = target_f - new_w as f32;
    let dh = target_f - new_h as f32;
    let left = ((dw / 2.0 - 0.1).max(0.0)).round();
    let top = ((dh / 2.0 - 0.1).max(0.0)).round();

    let resized = image::imageops::resize(
    img,
    new_w,
    new_h,
    image::imageops::FilterType::Triangle,
    );

    let t = target_size as usize;
    let plane = t * t;
    let mut tensor = vec![114.0_f32 / 255.0; 3 * plane];

    for y in 0..new_h {
        for x in 0..new_w {
            let px = resized.get_pixel(x, y);
            let dst_x = x as usize + left as usize;
            let dst_y = y as usize + top as usize;

            let pos = dst_y * t + dst_x;
            tensor[pos] = px[0] as f32 / 255.0;             // R (канал 0)
            tensor[plane + pos] = px[1] as f32 / 255.0;     // G (канал 1)
            tensor[2 * plane + pos] = px[2] as f32 / 255.0; // B (канал 2)
        }
    }

    let info = LetterboxInfo { scale, left, top, orig_w, orig_h };

    (tensor, info)
}