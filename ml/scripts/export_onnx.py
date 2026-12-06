"""Экспорт YOLO в ONNX (raw + nms) и генерация model_manifest.json.

Пример:
    python ml/scripts/export_onnx.py ^
      --weights ml/runs/v0.1_n_640/weights/best.pt ^
      --out-dir ml/models ^
      --imgsz 640 ^
      --metrics ml/reports/v0.1_n_640/metrics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import onnxruntime as ort
import torch
import ultralytics
from ultralytics import YOLO


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def session_io(path: Path) -> dict:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    return {
        "input": {"name": inp.name, "shape": inp.shape, "type": inp.type},
        "output": {"name": out.name, "shape": out.shape, "type": out.type},
    }


def export_one(
    weights: str,
    out_path: Path,
    imgsz: int,
    opset: int,
    nms: bool,
    nms_conf: float = 0.10,
    nms_iou: float = 0.45,
) -> None:
    model = YOLO(weights)
    kwargs = dict(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        dynamic=False,
        nms=nms,
        simplify=True,
    )
    # Для nms=True пороги запекаются в граф. Запекаем низкий conf,
    # чтобы в Rust можно было поднять его фильтром, но не опустить.
    if nms:
        kwargs["conf"] = nms_conf
        kwargs["iou"] = nms_iou
    try:
        exported = model.export(**kwargs)
    except Exception as exc:
        print(f"simplify=True не сработал ({exc}); повторяю с simplify=False")
        kwargs["simplify"] = False
        exported = model.export(**kwargs)
    shutil.copy2(exported, out_path)
    print(f"ONNX: {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", default="ml/models")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--nms-conf", type=float, default=0.10, help="conf, запекаемый в NMS-ONNX")
    ap.add_argument("--nms-iou", type=float, default=0.45, help="iou, запекаемый в NMS-ONNX")
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--manifest-name", default="model_manifest.json")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.weights).stem

    raw_path = out_dir / f"{stem}_raw.onnx"
    nms_path = out_dir / f"{stem}_nms.onnx"
    export_one(args.weights, raw_path, args.imgsz, args.opset, nms=False)
    export_one(
        args.weights,
        nms_path,
        args.imgsz,
        args.opset,
        nms=True,
        nms_conf=args.nms_conf,
        nms_iou=args.nms_iou,
    )

    model = YOLO(args.weights)
    names = model.names
    if isinstance(names, dict):
        ordered_names = [names[i] for i in sorted(names)]
    else:
        ordered_names = list(names)
    class_space = "project4" if len(ordered_names) == 4 else "coco80"

    # Единый маппинг source class_id -> project class. Rust читает только его
    # и не переписывает код при переходе coco80 -> project4.
    if class_space == "project4":
        class_map = {
            str(i): {"project_id": i, "name": ordered_names[i]}
            for i in range(len(ordered_names))
        }
    else:
        class_map = {
            "2": {"project_id": 0, "name": "car"},
            "3": {"project_id": 3, "name": "motorcycle"},
            "5": {"project_id": 2, "name": "bus"},
            "7": {"project_id": 1, "name": "truck"},
        }

    metrics_payload = None
    if args.metrics:
        metrics_path = Path(args.metrics)
        if metrics_path.exists():
            metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))

    manifest = {
        "model_name": f"yolo11n_parking_{stem}",
        "version": stem,
        "class_space": class_space,
        "classes": ordered_names,
        "class_map": class_map,
        "ignore_unmapped_classes": True,
        "coco_keep": {"2": "car", "3": "motorcycle", "5": "bus", "7": "truck"} if class_space == "coco80" else None,
        "input_size": [args.imgsz, args.imgsz],
        "preprocess": {
            "letterbox": "square, pad 114, centered, INTER_LINEAR",
            "color": "BGR -> RGB",
            "normalize": "float32 / 255.0",
            "layout": "NCHW",
        },
        "output_coordinates": {
            "raw": f"letterbox_{args.imgsz}_xywh",
            "nms": f"letterbox_{args.imgsz}_xyxy",
            "note": "consumer must remove padding and divide by scale",
        },
        "nms_export": {
            "conf_baked": args.nms_conf,
            "iou_baked": args.nms_iou,
            "note": "conf can be raised by consumer, but not lowered without re-export; iou cannot be changed without re-export",
        },
        "files": {
            "raw": {"file": raw_path.name, "sha256": sha256(raw_path), **session_io(raw_path)},
            "nms": {"file": nms_path.name, "sha256": sha256(nms_path), **session_io(nms_path)},
        },
        "export": {
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "opset": args.opset,
            "imgsz": args.imgsz,
            "dynamic": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        "metrics": metrics_payload,
    }

    manifest_path = out_dir / args.manifest_name
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    # Удобный «последний» манифест для Rust.
    (out_dir / "model_manifest_latest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Manifest: {manifest_path}")
    print(json.dumps({"class_space": class_space, "nms_output": manifest["files"]["nms"]["output"]}, indent=2))


if __name__ == "__main__":
    main()
