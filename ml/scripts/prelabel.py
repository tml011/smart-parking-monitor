"""Предразметка кадров COCO-моделью YOLO.

Оставляет только car/truck/bus/motorcycle, переводит COCO ID в ID проекта
и пишет YOLO-файлы в 5 колонок (готово для обучения).

Пример:
    python ml/scripts/prelabel.py --source data/frames --out data/labels_source --preview data/preview_pre
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_NAMES = {0: "car", 1: "truck", 2: "bus", 3: "motorcycle"}
# COCO: car=2, motorcycle=3, bus=5, truck=7
COCO_TO_PROJECT = {2: 0, 3: 3, 5: 2, 7: 1}


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[float, float, float, float]:
    xc = (x1 + x2) / 2.0 / w
    yc = (y1 + y2) / 2.0 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return xc, yc, bw, bh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="папка с кадрами или один файл")
    ap.add_argument("--model", default="yolo11x.pt", help="COCO-модель для предразметки")
    ap.add_argument("--out", required=True, help="куда писать YOLO label-файлы")
    ap.add_argument("--preview", default=None, help="куда писать превью с боксами")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    source = Path(args.source)
    out = Path(args.out)
    preview = Path(args.preview) if args.preview else None
    out.mkdir(parents=True, exist_ok=True)
    if preview:
        preview.mkdir(parents=True, exist_ok=True)

    if source.is_dir():
        images = sorted(p for p in source.rglob("*") if p.suffix.lower() in IMG_EXTS)
    else:
        images = [source]
    if not images:
        raise SystemExit(f"Нет изображений: {source}")

    model = YOLO(args.model)
    counts: Counter[int] = Counter()
    total_boxes = 0

    results = model.predict(
        source=[str(p) for p in images],
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        classes=[2, 3, 5, 7],  # car, motorcycle, bus, truck; превью тоже будет чистым
        stream=True,
        verbose=False,
        rect=False,
    )

    for result in results:
        src_path = Path(result.path)
        if source.is_dir():
            try:
                rel = src_path.resolve().relative_to(source.resolve())
            except ValueError:
                rel = Path(src_path.name)
        else:
            rel = Path(src_path.name)

        h, w = result.orig_shape
        lines: list[str] = []
        boxes = result.boxes

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), coco_cls in zip(xyxy, cls):
                if int(coco_cls) not in COCO_TO_PROJECT:
                    continue
                pid = COCO_TO_PROJECT[int(coco_cls)]
                xc, yc, bw, bh = xyxy_to_yolo(float(x1), float(y1), float(x2), float(y2), w, h)
                xc = min(max(xc, 0.0), 1.0)
                yc = min(max(yc, 0.0), 1.0)
                bw = min(max(bw, 0.0), 1.0)
                bh = min(max(bh, 0.0), 1.0)
                if bw <= 1e-6 or bh <= 1e-6:
                    continue
                lines.append(f"{pid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                counts[pid] += 1
                total_boxes += 1

        label_path = out / rel.with_suffix(".txt")
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        if preview:
            vis = result.plot()
            preview_path = preview / rel.with_suffix(".jpg")
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(preview_path), vis)

    print(f"Изображений: {len(images)}")
    print(f"Боксов: {total_boxes}")
    print("По классам:", {PROJECT_NAMES[k]: v for k, v in sorted(counts.items())})
    print(f"Labels: {out}")
    if preview:
        print(f"Preview: {preview}")


if __name__ == "__main__":
    main()
