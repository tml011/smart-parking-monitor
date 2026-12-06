#[derive(Debug, Clone, Copy)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl BBox {
    pub fn bottom_center(&self) -> Point {
        let x_mid = (self.x1 + self.x2) / 2.0;
        Point{x: x_mid, y: self.y2}
    }

    pub fn area(&self) -> f32 {
        (self.x2 - self.x1).max(0.0) * (self.y2 - self.y1).max(0.0)
    }

    pub fn iou(&self, other: &BBox) -> f32 {
        let ix1 = self.x1.max(other.x1);
        let iy1 = self.y1.max(other.y1);
        let ix2 = self.x2.min(other.x2);
        let iy2 = self.y2.min(other.y2);

        let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
        let union = self.area() + other.area() - inter;
        // если union <= 0.0 -> вернуть 0.0, иначе inter / union
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }
}
    pub fn point_in_polygon(p: Point, polygon: &[[f32; 2]]) -> bool {
        if polygon.len() < 3 {
            return false
        }
        let mut inside = false;
        let mut j = polygon.len() - 1;
        for i in 0..polygon.len() {
            let [xi, yi] = polygon[i];
            let [xj, yj] = polygon[j];

            let crosses_y = (yi > p.y) != (yj > p.y);
            if crosses_y {
                let x_intersect = (xj - xi) * (p.y - yi) / (yj - yi) + xi;
                if p.x < x_intersect {
                inside = !inside;
                }
            }

            j = i;
        }
        inside
    }


#[cfg(test)]
mod tests {
    use super::*; // подтягивает все структуры и функции из geometry.rs

    #[test]
    fn test_iou_same_box() {
        let a = BBox { x1: 0.0, y1: 0.0, x2: 10.0, y2: 10.0 };
        assert!((a.iou(&a) - 1.0).abs() < 1e-6);
    }
    #[test]
    fn test_iou_no_overlap() {
        let a = BBox { x1: 0.0, y1: 0.0, x2: 10.0, y2: 10.0 };
        let b = BBox { x1: 20.0, y1: 20.0, x2: 30.0, y2: 30.0 };
        assert!((a.iou(&b) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_point_in_square() {
        let square = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        assert!(point_in_polygon(Point { x: 5.0, y: 5.0 }, &square));   // внутри -> true
        assert!(!point_in_polygon(Point { x: 15.0, y: 5.0 }, &square)); // снаружи -> false
    }
}

