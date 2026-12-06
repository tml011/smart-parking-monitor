"""Идемпотентное усиление ТОЛЬКО train-части датасета.

Что делает:
1. Удаляет старые oversample-копии os1_/os2_/os3_ и __osN.
2. Чистит мусорные COCO-боксы в train: area > 0.70 или < 0.0005.
3. Автодоразмечает motorcycle на detrac_ train через yolo11x (conf=0.45).
4. Делает oversampling: motorcycle x4, truck x3.
5. Удаляет train.cache.

Val/test не трогает.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TRAIN_IMAGES = Path("C:/parking/ml_ro/data/images/train")
TRAIN_LABELS = Path("C:/parking/ml_ro/data/labels/train")
OS_PREFIX_RE = re.compile(r"^os\d+_")
OS_SUFFIX_RE = re.compile(r"__os\d+$")


def parse_box(line: str):
    parts = line.split()
    if len(parts) != 5:
        return None
    try:
        cls = int(float(parts[0]))
        x, y, w, h = (float(v) for v in parts[1:])
    except ValueError:
        return None
    if cls not in (0, 1, 2, 3):
        return None
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        return None
    return cls, x, y, w, h


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    bb = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (aa + bb - inter + 1e-9)


def cleanup_oversampled() -> int:
    removed = 0
    for img in list(TRAIN_IMAGES.iterdir()):
        if not img.is_file() or img.suffix.lower() not in IMG_EXTS:
            continue
        if OS_PREFIX_RE.match(img.name) or OS_SUFFIX_RE.search(img.stem):
            img.unlink()
            lbl = TRAIN_LABELS / img.with_suffix(".txt").name
            if lbl.exists():
                lbl.unlink()
            removed += 1
    return removed


def filter_coco() -> dict:
    dropped_boxes = 0
    removed_images = 0
    for lbl in sorted(TRAIN_LABELS.glob("coco_*.txt")):
        keep: list[str] = []
        for raw in lbl.read_text(encoding="utf-8").splitlines():
            box = parse_box(raw)
            if box is None:
                dropped_boxes += 1
                continue
            _, _, _, w, h = box
            area = w * h
            if area > 0.70 or area < 0.0005:
                dropped_boxes += 1
                continue
            keep.append(raw.strip())
        if not keep:
            lbl.unlink()
            for ext in IMG_EXTS:
                img = TRAIN_IMAGES / (lbl.stem + ext)
                if img.exists():
                    img.unlink()
                    break
            removed_images += 1
        else:
            lbl.write_text("\n".join(keep) + "\n", encoding="utf-8")
    return {"dropped_boxes": dropped_boxes, "removed_images": removed_images}


def autolabel_motorcycles(model_name: str, conf: float, imgsz: int) -> dict:
    images = sorted(
        p for p in TRAIN_IMAGES.iterdir()
        if p.is_file() and p.name.startswith("detrac_") and p.suffix.lower() in IMG_EXTS
    )
    if not images:
        return {"images": 0, "added_boxes": 0, "skipped_overlap": 0}

    model = YOLO(model_name)
    added = 0
    added_images = 0
    skipped_overlap = 0
    # По одному изображению: список из 1750 файлов на этой связке
    # Ultralytics/PyTorch уходит в OOM даже при batch=1.
    for idx, src in enumerate(images, 1):
        if idx % 200 == 0:
            print(f"   autolabel: {idx}/{len(images)}")
        result = model.predict(
            source=str(src),
            classes=[3],
            conf=conf,
            imgsz=imgsz,
            device=0,
            verbose=False,
        )[0]
        img_path = Path(result.path)
        lbl = TRAIN_LABELS / img_path.with_suffix(".txt").name
        existing: list[tuple] = []
        if lbl.exists():
            for raw in lbl.read_text(encoding="utf-8").splitlines():
                box = parse_box(raw)
                if box is None:
                    continue
                cls, x, y, w, h = box
                existing.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        h, w = result.orig_shape
        lines: list[str] = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            for (x1, y1, x2, y2) in boxes.xyxy.cpu().numpy():
                nb = (float(x1) / w, float(y1) / h, float(x2) / w, float(y2) / h)
                if any(iou(nb, eb) > 0.45 for eb in existing):
                    skipped_overlap += 1
                    continue
                xc = (x1 + x2) / 2.0 / w
                yc = (y1 + y2) / 2.0 / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                if bw * bh < 0.0005:
                    continue
                lines.append(f"3 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        if lines:
            added += len(lines)
            added_images += 1
            with lbl.open("a", encoding="utf-8") as f:
                for line in lines:
                    f.write(line + "\n")
    return {
        "images": len(images),
        "added_boxes": added,
        "added_images": added_images,
        "skipped_overlap": skipped_overlap,
    }


def oversample() -> dict:
    images = sorted(
        p for p in TRAIN_IMAGES.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
        and not OS_PREFIX_RE.match(p.name)
    )
    moto = 0
    truck = 0
    copies = 0
    for img in images:
        lbl = TRAIN_LABELS / img.with_suffix(".txt").name
        if not lbl.exists():
            continue
        classes = set()
        for raw in lbl.read_text(encoding="utf-8").splitlines():
            box = parse_box(raw)
            if box:
                classes.add(box[0])
        if 3 in classes:
            prefixes = ["os1_", "os2_", "os3_"]
            moto += 1
        elif 1 in classes:
            prefixes = ["os1_", "os2_"]
            truck += 1
        else:
            continue
        for prefix in prefixes:
            dst_img = TRAIN_IMAGES / (prefix + img.name)
            dst_lbl = TRAIN_LABELS / (prefix + lbl.name)
            shutil.copy2(img, dst_img)
            shutil.copy2(lbl, dst_lbl)
            copies += 1
    return {"motorcycle_images_x4": moto, "truck_images_x3": truck, "copies": copies}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11m.pt", help="yolo11x на 16GB падает с OOM; m стабильнее")
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    for p in (TRAIN_IMAGES, TRAIN_LABELS):
        if not p.exists():
            raise SystemExit(f"Нет {p}")
        if "val" in p.parts or "test" in p.parts:
            raise SystemExit(f"Опасный путь: {p}")

    print("1. Удаляю старые oversample-копии...")
    removed_os = cleanup_oversampled()
    print(f"   Удалено: {removed_os}")

    print("2. Чищу мусорные COCO-боксы в train...")
    coco = filter_coco()
    print(f"   {coco}")

    print("3. Автодоразметка motorcycle на detrac_ train...")
    auto = autolabel_motorcycles(args.model, args.conf, args.imgsz)
    print(f"   {auto}")

    print("4. Oversampling motorcycle x4 / truck x3...")
    over = oversample()
    print(f"   {over}")

    cache = TRAIN_LABELS / "train.cache"
    if cache.exists():
        cache.unlink()
        print(f"5. Удалён cache: {cache}")

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "removed_oversampled": removed_os,
        "coco_filter": coco,
        "autolabel": auto,
        "oversample": over,
        "conf": args.conf,
        "imgsz": args.imgsz,
    }
    out = Path("C:/parking/ml_ro/data/enhance_train_manifest.json")
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nManifest: {out}")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
