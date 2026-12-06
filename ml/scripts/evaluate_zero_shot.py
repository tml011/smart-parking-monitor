"""Честный baseline zero-shot COCO-модели на нашем test.

Стоковая yolo11n.pt имеет COCO80 (car=2, motorcycle=3, bus=5, truck=7),
а наш test размечен project4 (0..3). Поэтому скрипт делает временную копию
test с ремапнутыми label-файлами и запускает yolo val с classes=[2,3,5,7].

Пример:
    python ml/scripts/evaluate_zero_shot.py ^
      --weights yolo11n.pt ^
      --data ml/configs/dataset.yaml ^
      --split test ^
      --out ml/reports/baseline_zero_shot
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_TO_COCO = {0: 2, 1: 7, 2: 5, 3: 3}  # car, truck, bus, motorcycle

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def resolve(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (root / p)


def remap_label(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        dst.write_text("", encoding="utf-8")
        return
    lines: list[str] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        if cls not in PROJECT_TO_COCO:
            continue
        parts[0] = str(PROJECT_TO_COCO[cls])
        lines.append(" ".join(parts))
    dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="ml/reports/baseline_zero_shot")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--keep-temp", action="store_true")
    args = ap.parse_args()

    data = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    root = Path(data.get("path", "."))
    if not root.is_absolute():
        root = (Path(args.data).parent / root).resolve()

    split_value = data.get(args.split)
    if not split_value:
        raise SystemExit(f"В {args.data} нет ключа {args.split}")
    if isinstance(split_value, list) or str(split_value).endswith(".txt"):
        raise SystemExit("Скрипт поддерживает только папку images/<split>, а не список .txt")

    test_dir = resolve(root, str(split_value))
    labels_dir = resolve(root, str(split_value).replace("images", "labels", 1))
    if not test_dir.exists():
        raise SystemExit(f"Нет test-изображений: {test_dir}")

    temp_root = Path(tempfile.mkdtemp(prefix="zero_shot_"))
    try:
        dst_images = temp_root / "images" / args.split
        dst_labels = temp_root / "labels" / args.split
        shutil.copytree(test_dir, dst_images)

        for img in sorted(dst_images.rglob("*")):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            rel = img.relative_to(dst_images)
            remap_label(labels_dir / rel.with_suffix(".txt"), dst_labels / rel.with_suffix(".txt"))

        temp_yaml = temp_root / "dataset_zero.yaml"
        temp_yaml.write_text(
            yaml.safe_dump(
                {
                    "path": str(temp_root),
                    "train": f"images/{args.split}",
                    "val": f"images/{args.split}",
                    "test": f"images/{args.split}",
                    "names": {i: name for i, name in enumerate(COCO_NAMES)},
                },
                allow_unicode=True,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        model = YOLO(args.weights)
        metrics = model.val(
            data=str(temp_yaml),
            split=args.split,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            classes=[2, 3, 5, 7],
            plots=True,
            project="ml/runs/val_zero_shot",
            name=Path(args.out).name,
            verbose=True,
        )

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        summary = metrics.summary()
        keep = {"car", "motorcycle", "bus", "truck"}
        summary = [row for row in summary if str(row.get("Class", "")) in keep] or summary
        if summary:
            with (out / "per_class.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
                writer.writeheader()
                writer.writerows(summary)

        payload = {
            "weights": args.weights,
            "data": args.data,
            "split": args.split,
            "imgsz": args.imgsz,
            "conf": args.conf,
            "iou": args.iou,
            "classes_coco": [2, 3, 5, 7],
            "class_mapping": {"car": 2, "truck": 7, "bus": 5, "motorcycle": 3},
            "overall": jsonable(metrics.results_dict),
            "per_class": jsonable(summary),
            "speed_ms": jsonable(getattr(metrics, "speed", {})),
            "save_dir": str(getattr(metrics, "save_dir", "")),
        }
        (out / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    finally:
        if not args.keep_temp:
            shutil.rmtree(temp_root, ignore_errors=True)
        else:
            print(f"Temp dataset: {temp_root}")


if __name__ == "__main__":
    main()
