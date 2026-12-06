"""Reference-инференс ONNX: препроцессинг, postprocess, golden JSON.

Пример:
    python ml/scripts/reference_infer.py ^
      --model ml/models/best_nms.onnx ^
      --source data/images/test ^
      --golden-dir ml/golden ^
      --out ml/reports/onnx_predictions ^
      --conf 0.25 --iou 0.45 --imgsz 640 --save-preview

Для zero-shot COCO-модели добавить --class-space coco80.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_NAMES = {0: "car", 1: "truck", 2: "bus", 3: "motorcycle"}
# COCO -> project
COCO_TO_PROJECT = {2: 0, 3: 3, 5: 2, 7: 1}


def letterbox(img: np.ndarray, new_shape: int = 640, color: tuple[int, int, int] = (114, 114, 114)):
    h, w = img.shape[:2]
    scale = min(new_shape / w, new_shape / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    dw, dh = new_shape - nw, new_shape - nh
    # Как в Ultralytics LetterBox: left = round(dw/2 - 0.1), right = round(dw/2 + 0.1).
    # Rust должен считать так же; (dw // 2) может дать сдвиг на 1 px.
    left = int(round(dw / 2 - 0.1))
    right = int(round(dw / 2 + 0.1))
    top = int(round(dh / 2 - 0.1))
    bottom = int(round(dh / 2 + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, left, top


def preprocess(img: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, int, int]:
    padded, scale, left, top = letterbox(img, imgsz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None]
    return np.ascontiguousarray(x), scale, left, top


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.array([], dtype=int)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.array(keep, dtype=int)


def scale_boxes(boxes: np.ndarray, scale: float, left: int, top: int, w: int, h: int) -> np.ndarray:
    boxes = boxes.astype(np.float32).copy()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / scale
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
    return boxes


def map_class(
    source_cls: int,
    class_space: str,
    class_map: dict[str, dict] | None = None,
) -> tuple[int, str] | None:
    if class_map is not None:
        entry = class_map.get(str(source_cls))
        if entry is None:
            return None
        return int(entry["project_id"]), str(entry["name"])
    if class_space == "project4":
        name = PROJECT_NAMES.get(source_cls)
        if name is None:
            return None
        return source_cls, name
    if class_space == "coco80":
        pid = COCO_TO_PROJECT.get(source_cls)
        if pid is None:
            return None
        return pid, PROJECT_NAMES[pid]
    raise ValueError(f"unknown class_space: {class_space}")


def parse_raw(
    y: np.ndarray,
    scale: float,
    left: int,
    top: int,
    w: int,
    h: int,
    conf: float,
    iou: float,
    class_space: str,
    class_map: dict[str, dict] | None = None,
):
    # y: [1, 4+nc, N] или [1, N, 4+nc]
    if y.ndim != 3:
        raise ValueError(f"raw output must be 3D, got {y.shape}")
    nc_guess = 4 if class_space == "project4" else 80
    if y.shape[1] == 4 + nc_guess:
        pred = y[0].T
    elif y.shape[2] == 4 + nc_guess:
        pred = y[0]
    else:
        # fallback: меньшее измерение считаем числом признаков
        if y.shape[1] < y.shape[2]:
            pred = y[0].T
        else:
            pred = y[0]

    boxes_xywh = pred[:, :4]
    scores_all = pred[:, 4:]
    src_cls = scores_all.argmax(axis=1)
    scores = scores_all.max(axis=1)
    mask = scores >= conf
    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    src_cls = src_cls[mask]

    # xywh -> xyxy
    boxes = np.empty_like(boxes_xywh)
    boxes[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
    boxes[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
    boxes[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
    boxes[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

    # class-aware NMS
    keep: list[int] = []
    for c in np.unique(src_cls):
        idx = np.where(src_cls == c)[0]
        k = nms(boxes[idx], scores[idx], iou)
        keep.extend(idx[k].tolist())
    keep_arr = np.array(sorted(keep), dtype=int)
    if len(keep_arr) == 0:
        return []

    boxes = boxes[keep_arr]
    scores = scores[keep_arr]
    src_cls = src_cls[keep_arr]
    boxes = scale_boxes(boxes, scale, left, top, w, h)

    dets = []
    for box, score, sc in zip(boxes, scores, src_cls):
        mapped = map_class(int(sc), class_space, class_map)
        if mapped is None:
            continue
        pid, name = mapped
        dets.append(
            {
                "class_id": int(pid),
                "source_class_id": int(sc),
                "class_name": name,
                "confidence": float(score),
                "bbox_xyxy": [float(v) for v in box],
            }
        )
    dets.sort(key=lambda d: d["confidence"], reverse=True)
    return dets


def parse_nms(
    y: np.ndarray,
    scale: float,
    left: int,
    top: int,
    w: int,
    h: int,
    conf: float,
    class_space: str,
    class_map: dict[str, dict] | None = None,
):
    if y.ndim != 3:
        raise ValueError(f"nms output must be 3D, got {y.shape}")
    if y.shape[-1] == 6:
        rows = y[0]
    elif y.shape[1] == 6:
        rows = y[0].T
    else:
        raise ValueError(f"nms output must have 6 values per row, got {y.shape}")

    dets = []
    for row in rows:
        if len(row) < 6:
            continue
        x1, y1, x2, y2, score, sc = row[:6]
        if float(score) < conf:
            continue
        mapped = map_class(int(round(float(sc))), class_space, class_map)
        if mapped is None:
            continue
        pid, name = mapped
        dets.append(
            {
                "class_id": int(pid),
                "source_class_id": int(round(float(sc))),
                "class_name": name,
                "confidence": float(score),
                "bbox_xyxy": [float(x1), float(y1), float(x2), float(y2)],
            }
        )
    if not dets:
        return []
    boxes = np.array([d["bbox_xyxy"] for d in dets], dtype=np.float32)
    boxes = scale_boxes(boxes, scale, left, top, w, h)
    for d, b in zip(dets, boxes):
        d["bbox_xyxy"] = [float(v) for v in b]
    dets.sort(key=lambda d: d["confidence"], reverse=True)
    return dets


def draw(img: np.ndarray, dets: list[dict]) -> np.ndarray:
    out = img.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox_xyxy"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f'{d["class_name"]} {d["confidence"]:.2f}'
        cv2.putText(out, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default=None, help="папка для JSON или один .json")
    ap.add_argument("--golden-dir", default=None)
    ap.add_argument("--preview-dir", default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--class-space", choices=["auto", "project4", "coco80"], default="project4")
    ap.add_argument("--manifest", default=None, help="model_manifest.json: взять class_space и class_map оттуда")
    ap.add_argument("--provider", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-preview", action="store_true")
    args = ap.parse_args()

    model_path = Path(args.model)
    session = ort.InferenceSession(
        str(model_path),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        if args.provider == "cuda"
        else ["CPUExecutionProvider"],
    )
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]

    model_imgsz = args.imgsz
    if len(inp.shape) == 4 and all(isinstance(v, int) for v in inp.shape[2:]):
        if inp.shape[2] != inp.shape[3]:
            print(f"WARNING: модель ждёт не квадратный вход {inp.shape[2:]}", flush=True)
        if inp.shape[2] != model_imgsz:
            print(
                f"WARNING: модель ждёт {inp.shape[2]}px, а --imgsz={model_imgsz}; "
                f"использую {inp.shape[2]}px из ONNX.",
                flush=True,
            )
            model_imgsz = int(inp.shape[2])

    source = Path(args.source)
    images = sorted(p for p in source.rglob("*") if p.suffix.lower() in IMG_EXTS) if source.is_dir() else [source]
    if args.limit:
        images = images[: args.limit]
    if not images:
        raise SystemExit(f"Нет изображений: {source}")

    class_space = args.class_space
    class_map = None
    if args.manifest:
        manifest_data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        class_map = manifest_data.get("class_map")
        manifest_class_space = manifest_data.get("class_space")
        if manifest_class_space:
            if class_space not in ("auto", manifest_class_space):
                print(
                    f"WARNING: --class-space={class_space}, но в manifest {manifest_class_space}; "
                    "использую manifest."
                )
            class_space = manifest_class_space
        print(f"Manifest: class_space={class_space}, class_map entries={len(class_map or {})}")

    if class_space == "auto":
        shape = out.shape
        features = shape[1] if len(shape) == 3 and shape[1] < shape[2] else shape[2] if len(shape) == 3 else None
        if features == 4 + 80:
            class_space = "coco80"
        elif features == 4 + 4:
            class_space = "project4"
        else:
            class_space = "project4"
            print(f"Не смог определить class_space по shape {shape}, использую project4")

    out_dir = None
    out_file = None
    if args.out:
        out_path = Path(args.out)
        if out_path.suffix.lower() == ".json":
            out_file = out_path
            if len(images) > 1:
                raise SystemExit("--out с одним .json можно использовать только для одного изображения")
        else:
            out_dir = out_path
            out_dir.mkdir(parents=True, exist_ok=True)

    golden_dir = Path(args.golden_dir) if args.golden_dir else None
    if golden_dir:
        golden_dir.mkdir(parents=True, exist_ok=True)

    preview_dir = Path(args.preview_dir) if args.preview_dir else None
    if args.save_preview and preview_dir is None:
        preview_dir = (out_dir or model_path.parent) / "preview"
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)

    for image_path in images:
        img = cv2.imread(str(image_path))
        if img is None:
            print(f"Не читается: {image_path}")
            continue
        if source.is_dir():
            try:
                rel = image_path.resolve().relative_to(source.resolve())
            except ValueError:
                rel = Path(image_path.name)
        else:
            rel = Path(image_path.name)

        h, w = img.shape[:2]
        x, scale, left, top = preprocess(img, model_imgsz)
        y = session.run([out.name], {inp.name: x})[0]

        if y.ndim == 3 and (y.shape[-1] == 6 or y.shape[1] == 6):
            dets = parse_nms(y, scale, left, top, w, h, args.conf, class_space, class_map)
            kind = "nms"
        else:
            dets = parse_raw(y, scale, left, top, w, h, args.conf, args.iou, class_space, class_map)
            kind = "raw"

        payload = {
            "schema_version": "1.0",
            "model": str(model_path),
            "output_kind": kind,
            "class_space": class_space,
            "class_map": class_map,
            "input_size": [model_imgsz, model_imgsz],
            # image относителен source/golden; source_image — исходный путь для трассировки.
            "image": rel.as_posix(),
            "source_image": str(image_path),
            "width": w,
            "height": h,
            "detections": dets,
        }
        text = json.dumps(payload, indent=2, ensure_ascii=False)

        if out_dir:
            out_json = out_dir / rel.with_suffix(".json")
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(text, encoding="utf-8")
        if out_file:
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(text, encoding="utf-8")
        if golden_dir:
            golden_img = golden_dir / rel
            golden_img.parent.mkdir(parents=True, exist_ok=True)
            if image_path.resolve() != golden_img.resolve():
                shutil.copy2(image_path, golden_img)
            golden_json = golden_dir / rel.with_suffix(".json")
            golden_json.parent.mkdir(parents=True, exist_ok=True)
            golden_json.write_text(text, encoding="utf-8")
        if preview_dir:
            preview_path = preview_dir / rel.with_suffix(".jpg")
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(preview_path), draw(img, dets))

        print(f"{rel.as_posix()}: {len(dets)} detections ({kind}, {class_space})")


if __name__ == "__main__":
    main()
