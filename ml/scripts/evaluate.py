"""Оценка YOLO на test split и сохранение метрик в JSON/CSV.

Пример:
    python ml/scripts/evaluate.py ^
      --weights ml/runs/v0.1_n_640/weights/best.pt ^
      --data ml/configs/dataset.yaml ^
      --split test ^
      --out ml/reports/v0.1_n_640
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ultralytics import YOLO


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001, help="низкий conf для полных PR-кривых")
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--project", default="ml/runs/val")
    ap.add_argument("--name", default="eval")
    args = ap.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        plots=True,
        project=args.project,
        name=args.name,
        verbose=True,
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary = metrics.summary()
    if summary:
        with (out / "per_class.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)

    payload = {
        "weights": str(args.weights),
        "data": str(args.data),
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "overall": jsonable(metrics.results_dict),
        "per_class": jsonable(summary),
        "speed_ms": jsonable(getattr(metrics, "speed", {})),
        "save_dir": str(getattr(metrics, "save_dir", "")),
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
