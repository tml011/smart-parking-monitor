"""Осторожная автодоразметка motorcycle на train-кадрах UA-DETRAC.

Использует COCO-модель (по умолчанию yolo11x.pt), класс 3 (motorcycle).
Пишет ТОЛЬКО в train/labels, с бэкапом. Val/test не трогает.

Сначала dry-run:
    python ml/scripts/autolabel_motorcycles.py --dry-run --limit 100

Потом боевой запуск:
    python ml/scripts/autolabel_motorcycles.py --conf 0.5
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_ua_root(raw_root: Path) -> Path:
    for name in ("ua_detrac", "valid"):
        root = raw_root / name
        if (root / "data.yaml").exists():
            return root
    raise SystemExit("Не найден UA-DETRAC root")


def xyxy_to_yolo(x1, y1, x2, y2, w, h):
    return (
        (x1 + x2) / 2.0 / w,
        (y1 + y2) / 2.0 / h,
        (x2 - x1) / w,
        (y2 - y1) / h,
    )


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-9)


def existing_boxes(label: Path) -> list[tuple[float, float, float, float]]:
    if not label.exists():
        return []
    boxes = []
    for line in label.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        try:
            x, y, w, h = map(float, p[1:])
        except ValueError:
            continue
        boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="C:/parking/ml_ro/data/raw")
    ap.add_argument("--ua-root", default=None)
    ap.add_argument("--model", default="yolo11x.pt")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-per-image", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    raw_root = Path(args.raw_root)
    ua_root = Path(args.ua_root) if args.ua_root else find_ua_root(raw_root)
    images_dir = ua_root / "train" / "images"
    labels_dir = ua_root / "train" / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        raise SystemExit(f"Нет {images_dir} или {labels_dir}")

    marker = ua_root / "train" / "motorcycle_autolabel.json"
    if marker.exists() and not args.force:
        print(f"Уже размечено: {marker}. Для повторного запуска --force")
        print(marker.read_text(encoding="utf-8"))
        return

    images = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if args.limit:
        images = images[: args.limit]
    if not images:
        raise SystemExit("Нет изображений")

    backup = ua_root / "train" / "labels_backup_motorcycle"
    if not args.dry_run and not backup.exists():
        shutil.copytree(labels_dir, backup)
        print(f"Бэкап: {backup}")

    model = YOLO(args.model)
    added_images = 0
    added_boxes = 0
    skipped_overlap = 0
    skipped_small = 0

    results = model.predict(
        source=[str(p) for p in images],
        classes=[3],
        conf=args.conf,
        imgsz=args.imgsz,
        stream=True,
        verbose=False,
        rect=False,
    )

    for result in results:
        img_path = Path(result.path)
        label_path = labels_dir / img_path.with_suffix(".txt").name
        h, w = result.orig_shape
        old = existing_boxes(label_path)
        lines: list[str] = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            for (x1, y1, x2, y2) in xyxy[: args.max_per_image]:
                nb = (float(x1) / w, float(y1) / h, float(x2) / w, float(y2) / h)
                area = max(0.0, nb[2] - nb[0]) * max(0.0, nb[3] - nb[1])
                if area < 0.0005:
                    skipped_small += 1
                    continue
                if any(iou(nb, ob) > 0.7 for ob in old):
                    skipped_overlap += 1
                    continue
                xc, yc, bw, bh = xyxy_to_yolo(x1, y1, x2, y2, w, h)
                lines.append(f"3 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

        if not lines:
            continue
        added_images += 1
        added_boxes += len(lines)
        if not args.dry_run:
            with label_path.open("a", encoding="utf-8") as f:
                for line in lines:
                    f.write(line + "\n")

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "images": len(images),
        "added_images": added_images,
        "added_boxes": added_boxes,
        "skipped_overlap": skipped_overlap,
        "skipped_small": skipped_small,
        "dry_run": args.dry_run,
        "backup": str(backup) if not args.dry_run else None,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if not args.dry_run:
        marker.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Marker: {marker}")


if __name__ == "__main__":
    main()
