"""Сборка финального датасета Smart Parking Monitor.

Источники:
  data/raw/valid (UA-DETRAC 10K, Roboflow YOLO) — CCTV-основа;
  data/raw/coco (COCO val2017 images + YOLO labels) — motorcycle/bus/truck/car.

Результат:
  data/images/{train,val,test}
  data/labels/{train,val,test}
  data/manifest.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PROJECT_NAMES = {0: "car", 1: "truck", 2: "bus", 3: "motorcycle"}
# ВАЖНО: data.yaml у Roboflow-сборки UA-DETRAC врёт — классы там просто
# расставлены по алфавиту. Реальные сырые ID в label-файлах:
#   0 -> others/грузовики/спецтехника -> truck (1)
#   1 -> car                         -> car   (0)
#   2 -> van/минивэны                -> car   (0)
#   3 -> bus                         -> bus   (2)
UA_RAW_MAP = {0: 1, 1: 0, 2: 0, 3: 2}
COCO_MAP = {2: 0, 7: 1, 5: 2, 3: 3}
# COCO-мусор: салоны автобусов/крупные планы и точки за рекой.
COCO_MIN_AREA = 0.0005
COCO_MAX_AREA = 0.80
SEQ_RE = re.compile(r"(MVI_\d+)")


@dataclass
class Record:
    image: Path
    label: Path
    seq: str
    split: str
    lines: list[str]
    source: str

    @property
    def objects(self) -> int:
        return len(self.lines)


def list_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)


def label_for(image: Path, images_dir: Path) -> Path:
    return (images_dir.parent / "labels" / image.relative_to(images_dir)).with_suffix(".txt")


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def parse_mapped_lines(
    label_path: Path,
    mapping: dict[int, int],
    allowed_source: set[int] | None = None,
    min_area: float | None = None,
    max_area: float | None = None,
) -> tuple[list[str], int, int]:
    """Возвращает (строки проекта, unknown класса, invalid строк)."""
    if not label_path.exists():
        return [], 0, 0
    out: list[str] = []
    unknown = 0
    invalid = 0
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if len(parts) != 5:
            invalid += 1
            continue
        try:
            src_cls = int(float(parts[0]))
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            invalid += 1
            continue
        if allowed_source is not None and src_cls not in allowed_source:
            continue
        if src_cls not in mapping:
            unknown += 1
            continue
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            invalid += 1
            continue
        area = w * h
        if min_area is not None and area < min_area:
            invalid += 1
            continue
        if max_area is not None and area > max_area:
            invalid += 1
            continue
        out.append(f"{mapping[src_cls]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return out, unknown, invalid


def find_ua_root(raw_root: Path, explicit: str | None) -> Path:
    if explicit:
        root = Path(explicit)
        if (root / "data.yaml").exists():
            return root
        raise SystemExit(f"Нет data.yaml в {root}")
    for name in ("ua_detrac", "valid"):
        root = raw_root / name
        if (root / "data.yaml").exists():
            return root
    raise SystemExit("Не найден UA-DETRAC root: data/raw/ua_detrac или data/raw/valid")


def load_ua(ua_root: Path, warnings: list[str]) -> tuple[list[Record], dict[int, str]]:
    data = read_yaml(ua_root / "data.yaml")
    names = data.get("names", [])
    if isinstance(names, dict):
        id_to_name = {int(k): str(v) for k, v in names.items()}
    else:
        id_to_name = {i: str(v) for i, v in enumerate(names)}
    # data.yaml не используем для маппинга: там классы перепутаны.
    # Сырые ID проверены по train_batch и распределению объектов.
    id_to_project = dict(UA_RAW_MAP)
    warnings.append(
        "UA-DETRAC: data.yaml содержит перепутанные имена классов; "
        "использован проверенный raw mapping 0->truck, 1->car, 2->car(van), 3->bus."
    )
    print("UA-DETRAC data.yaml names (НЕ доверять):", {k: v for k, v in id_to_name.items()})
    print("UA-DETRAC raw map:", {k: f"raw {k} -> {PROJECT_NAMES[v]}" for k, v in id_to_project.items()})

    records: list[Record] = []
    split_dirs = [
        ("train", ua_root / "train" / "images"),
        ("valid", ua_root / "images"),
        ("test", ua_root / "test" / "images"),
    ]
    # alternate layouts
    if not (ua_root / "images").exists() and (ua_root / "valid" / "images").exists():
        split_dirs = [
            ("train", ua_root / "train" / "images"),
            ("valid", ua_root / "valid" / "images"),
            ("test", ua_root / "test" / "images"),
        ]

    for split, images_dir in split_dirs:
        if not images_dir.exists():
            if split == "test":
                warnings.append("UA-DETRAC: исходный test не найден — test будет собран из отложенных train-последовательностей")
            continue
        for img in list_images(images_dir):
            lbl = label_for(img, images_dir)
            lines, unknown, invalid = parse_mapped_lines(lbl, id_to_project)
            if unknown:
                warnings.append(f"UA-DETRAC {lbl.name}: неизвестных классов {unknown}")
            if invalid:
                warnings.append(f"UA-DETRAC {lbl.name}: невалидных строк {invalid}")
            if not lbl.exists():
                warnings.append(f"UA-DETRAC: нет label для {img.name} — пропуск")
                continue
            if not lines:
                continue
            m = SEQ_RE.search(img.name)
            seq = m.group(1) if m else img.stem
            records.append(Record(img, lbl, seq, split, lines, "ua_detrac"))
    return records, id_to_name


def split_ua(
    records: list[Record],
    seed: int,
    target_total: int,
    warnings: list[str],
) -> dict[str, list[Record]]:
    rng = random.Random(seed)
    train = [r for r in records if r.split == "train"]
    valid = [r for r in records if r.split == "valid"]
    test = [r for r in records if r.split == "test"]

    valid_seqs = {r.seq for r in valid}
    before = len(train)
    train = [r for r in train if r.seq not in valid_seqs]
    if before != len(train):
        warnings.append(
            f"UA-DETRAC: из train удалено {before - len(train)} кадров, "
            "чей sequence встречается в valid (утечка Roboflow-сплита)."
        )

    if test:
        test_seqs = {r.seq for r in test}
        train = [r for r in train if r.seq not in test_seqs]
        valid = [r for r in valid if r.seq not in test_seqs]
    else:
        # test нет: откладываем целые train-последовательности.
        by_seq: dict[str, list[Record]] = defaultdict(list)
        for r in train:
            by_seq[r.seq].append(r)
        seqs = list(by_seq)
        rng.shuffle(seqs)
        # Берём ~15% последовательностей, а не просто первые, пока не наберётся
        # нужное число кадров: иначе test может состоять из 2-3 сцен.
        n_test_seqs = max(1, round(len(seqs) * 0.15))
        picked_seqs = set(seqs[:n_test_seqs])
        test = [r for r in train if r.seq in picked_seqs]
        train = [r for r in train if r.seq not in picked_seqs]
        warnings.append(
            f"UA-DETRAC: test собран из {len(picked_seqs)} отложенных train-последовательностей; "
            "исходного test в датасете нет."
        )

    target_train = max(1, round(target_total * 0.70))
    target_val = max(1, round(target_total * 0.15))
    target_test = max(1, round(target_total * 0.15))

    def sample(items: list[Record], n: int) -> list[Record]:
        if len(items) <= n:
            return items[:]
        return rng.sample(items, n)

    train = sample(train, target_train)
    valid = sample(valid, target_val)
    test = sample(test, target_test)
    return {"train": train, "val": valid, "test": test}


def load_coco(coco_root: Path, seed: int, warnings: list[str]) -> dict[str, list[Record]]:
    images_dir = coco_root / "images"
    labels_dir = coco_root / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        warnings.append(f"COCO: нет {images_dir} или {labels_dir} — COCO пропущен")
        return {"train": [], "val": [], "test": []}

    images = {p.stem: p for p in list_images(images_dir)}
    labels = {p.stem: p for p in labels_dir.rglob("*.txt")}
    print(f"COCO: images={len(images)}, labels={len(labels)}, matched={len(set(images) & set(labels))}")

    rare: list[Record] = []
    car_only: list[Record] = []
    no_target = 0
    unknown_total = 0
    invalid_total = 0
    for stem in sorted(set(images) & set(labels)):
        img = images[stem]
        lbl = labels[stem]
        lines, unknown, invalid = parse_mapped_lines(
            lbl,
            COCO_MAP,
            allowed_source={2, 3, 5, 7},
            min_area=COCO_MIN_AREA,
            max_area=COCO_MAX_AREA,
        )
        unknown_total += unknown
        invalid_total += invalid
        if not lines:
            no_target += 1
            continue
        present = {int(line.split()[0]) for line in lines}
        record = Record(img, lbl, stem, "all", lines, "coco")
        if present & {3, 1, 2}:  # motorcycle, truck, bus (project IDs)
            rare.append(record)
        elif present == {0}:
            car_only.append(record)
        else:
            no_target += 1

    if unknown_total:
        warnings.append(f"COCO: неизвестных классов {unknown_total} — пропущены")
    if invalid_total:
        warnings.append(
            f"COCO: отфильтровано {invalid_total} строк (невалидные координаты, "
            f"площадь < {COCO_MIN_AREA:.4f} или > {COCO_MAX_AREA:.2f})"
        )

    rng = random.Random(seed)
    rng.shuffle(car_only)
    selected = rare + car_only[:400]
    rng.shuffle(selected)
    print(f"COCO: rare (motorcycle/truck/bus)={len(rare)}, car-only={len(car_only)}, selected={len(selected)}")

    n = len(selected)
    if n == 0:
        return {"train": [], "val": [], "test": []}
    n_train = int(round(n * 0.70))
    n_val = int(round(n * 0.15))
    n_train = min(max(1, n_train), max(1, n - 2))
    n_val = min(max(1, n_val), max(1, n - n_train - 1))
    train = selected[:n_train]
    val = selected[n_train : n_train + n_val]
    test = selected[n_train + n_val :]

    # Oversample редкие классы COCO в train: motorcycle и truck.
    rare_train = [
        r for r in train
        if any(line.split()[0] in {"1", "3"} for line in r.lines)
    ]
    train = train + rare_train + rare_train
    rng.shuffle(train)
    warnings.append(
        f"COCO: train oversample x3 для motorcycle/truck: "
        f"{len(rare_train)} уникальных -> {len(train)} записей в train."
    )
    return {"train": train, "val": val, "test": test}


def copy_records(
    split_records: dict[str, list[Record]],
    out_images: Path,
    out_labels: Path,
    summary: dict,
    seed: int,
) -> None:
    for split, records in split_records.items():
        (out_images / split).mkdir(parents=True, exist_ok=True)
        (out_labels / split).mkdir(parents=True, exist_ok=True)
        used_names: set[str] = set()
        for r in records:
            prefix = "detrac_" if r.source == "ua_detrac" else "coco_"
            dst_name = prefix + r.image.name
            if dst_name in used_names:
                stem, suffix = Path(dst_name).stem, Path(dst_name).suffix
                i = 2
                while f"{stem}__os{i}{suffix}" in used_names:
                    i += 1
                dst_name = f"{stem}__os{i}{suffix}"
            used_names.add(dst_name)
            dst_img = out_images / split / dst_name
            dst_lbl = out_labels / split / Path(dst_name).with_suffix(".txt").name
            shutil.copy2(r.image, dst_img)
            dst_lbl.write_text("\n".join(r.lines) + ("\n" if r.lines else ""), encoding="utf-8")
            bucket = summary.setdefault(r.source, {}).setdefault(
                split, {"images": 0, "objects": 0, "per_class": Counter()}
            )
            bucket["images"] += 1
            bucket["objects"] += len(r.lines)
            for line in r.lines:
                bucket["per_class"][int(line.split()[0])] += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="C:/parking/ml_ro/data/raw")
    ap.add_argument("--out-root", default="C:/parking/ml_ro/data")
    ap.add_argument("--ua-root", default=None)
    ap.add_argument("--coco-root", default=None)
    ap.add_argument("--target-ua", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_root = Path(args.raw_root)
    out_root = Path(args.out_root)
    ua_root = find_ua_root(raw_root, args.ua_root)
    coco_root = Path(args.coco_root) if args.coco_root else raw_root / "coco"
    warnings: list[str] = []

    out_images = out_root / "images"
    out_labels = out_root / "labels"
    protected = [raw_root.resolve(), (out_root / "test_frames").resolve()]
    for target in (out_images, out_labels):
        target = target.resolve()
        for p in protected:
            if target == p or target in p.parents or p in target.parents:
                raise SystemExit(f"Опасная очистка: {target} пересекается с {p}")
        if target.exists():
            count = sum(1 for _ in target.rglob("*"))
            shutil.rmtree(target)
            print(f"Очищено: {target} ({count} файлов/папок)")

    print(f"UA root: {ua_root}")
    print(f"COCO root: {coco_root}")

    ua_records, _ = load_ua(ua_root, warnings)
    ua_splits = split_ua(ua_records, args.seed, args.target_ua, warnings)
    coco_splits = load_coco(coco_root, args.seed, warnings)

    summary: dict = {}
    copy_records(ua_splits, out_images, out_labels, summary, args.seed)
    copy_records(coco_splits, out_images, out_labels, summary, args.seed)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "target_ua": args.target_ua,
        "class_names": PROJECT_NAMES,
        "ua_root": str(ua_root),
        "coco_root": str(coco_root),
        "summary": {
            source: {
                split: {
                    "images": data["images"],
                    "objects": data["objects"],
                    "per_class": {PROJECT_NAMES[k]: v for k, v in sorted(data["per_class"].items())},
                }
                for split, data in split_data.items()
            }
            for source, split_data in summary.items()
        },
        "warnings": warnings,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if warnings:
        print("\nWARNINGS:")
        for warning in warnings:
            print(f"  - {warning}")

    print("\n=== СВОДКА ПО ИСТОЧНИКАМ ===")
    for source, split_data in summary.items():
        print(source)
        for split in ("train", "val", "test"):
            data = split_data.get(split)
            if not data:
                print(f"  {split}: 0")
                continue
            print(f"  {split}: {data['images']} изображений, {data['objects']} объектов")
            print(f"    {dict(sorted((PROJECT_NAMES[k], v) for k, v in data['per_class'].items()))}")

    total = {"train": 0, "val": 0, "test": 0}
    for split in total:
        total[split] = sum(
            data.get(split, {}).get("images", 0) for data in summary.values()
        )
    print("\nВсего изображений:", total)
    print(f"Manifest: {out_root / 'manifest.json'}")

    cfg_path = Path("C:/parking/ml_ro/ml/configs/dataset.yaml")
    if cfg_path.exists():
        cfg = read_yaml(cfg_path)
        expected = "C:/parking/ml_ro/data"
        if str(cfg.get("path", "")).replace("\\", "/") == expected:
            print(f"dataset.yaml path OK: {expected}")
        else:
            print(f"WARNING: dataset.yaml path={cfg.get('path')} (ожидалось {expected})")


if __name__ == "__main__":
    main()
