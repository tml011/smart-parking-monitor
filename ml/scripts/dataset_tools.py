"""Инструменты датасета: split и stats.

Пример split:
    python ml/scripts/dataset_tools.py split ^
      --images data/frames ^
      --labels data/labels_source ^
      --out data ^
      --group-regex "^([^_]+)" ^
      --seed 42 ^
      --clean

Пример stats:
    python ml/scripts/dataset_tools.py stats ^
      --images data/images/train ^
      --labels data/labels/train ^
      --out data/stats_train.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {0: "car", 1: "truck", 2: "bus", 3: "motorcycle"}


def list_images(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)


def group_key(path: Path, images_root: Path, pattern: str | None) -> str:
    if pattern:
        m = re.match(pattern, path.stem)
        if m:
            return m.group(1) if m.groups() else m.group(0)
        return path.stem
    try:
        rel = path.relative_to(images_root)
    except ValueError:
        return path.parent.name
    # Если есть подпапка камеры/сцены — группируем по ней.
    if len(rel.parts) > 1:
        return rel.parts[0]
    return path.stem


def split_contiguous(images: list[Path], train: float, val: float) -> dict[str, list[Path]]:
    n = len(images)
    n_train = max(1, int(round(n * train)))
    n_val = max(1, int(round(n * val)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    return {
        "train": images[:n_train],
        "val": images[n_train : n_train + n_val],
        "test": images[n_train + n_val :],
    }


def cmd_split(args: argparse.Namespace) -> None:
    images_root = Path(args.images)
    labels_root = Path(args.labels)
    out = Path(args.out)
    images = list_images(images_root)
    if not images:
        raise SystemExit(f"Нет изображений: {images_root}")

    if args.clean:
        for sub in ("images", "labels", "splits"):
            target = (out / sub).resolve()
            for src in (images_root.resolve(), labels_root.resolve()):
                if src == target or target in src.parents:
                    raise SystemExit(
                        f"Опасный --clean: исходная папка {src} совпадает с {target} "
                        "или лежит внутри неё. Храни исходную разметку в data/labels_source, "
                        "а не в data/labels."
                    )
            if target.exists():
                shutil.rmtree(target)
                print(f"Очищено: {target}")
    else:
        stale = []
        for sub in ("images", "labels"):
            target = out / sub
            if target.exists() and any(target.rglob("*")):
                stale.append(str(target))
        if stale:
            print(
                "WARNING: целевые папки уже не пустые: "
                + ", ".join(stale)
                + ". Повторный split может оставить старые файлы в train/test. "
                "Запусти с --clean, чтобы пересобрать сплит с нуля."
            )

    groups: dict[str, list[Path]] = defaultdict(list)
    for p in images:
        groups[group_key(p, images_root, args.group_regex)].append(p)

    keys = sorted(groups)
    rng = random.Random(args.seed)

    if len(keys) >= 3:
        rng.shuffle(keys)
        n = len(keys)
        n_train = max(1, int(round(n * args.train)))
        n_val = max(1, int(round(n * args.val)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        split_paths = {
            "train": [p for k in keys[:n_train] for p in groups[k]],
            "val": [p for k in keys[n_train : n_train + n_val] for p in groups[k]],
            "test": [p for k in keys[n_train + n_val :] for p in groups[k]],
        }
        mode = f"group split by {len(keys)} groups"
    else:
        split_paths = split_contiguous(images, args.train, args.val)
        mode = "contiguous temporal split (groups < 3)"
        print(
            "WARNING: найдено меньше 3 групп/сцен. Сделан непрерывный сплит по сортировке имён. "
            "Для честного test добавь разные камеры/дни/сцены — иначе кадры почти одинаковые."
        )

    print("Изображений по сплитам:", {split: len(paths) for split, paths in split_paths.items()})
    for split, paths in split_paths.items():
        expected = len(images) * getattr(args, split)
        if expected > 0 and abs(len(paths) - expected) > 0.5 * expected:
            print(
                f"WARNING: {split} сильно перекошен: {len(paths)} из {len(images)} "
                f"(ожидалось ~{expected:.0f}). Проверь группы/сцены."
            )

    missing_labels = 0
    manifest: dict[str, object] = {
        "mode": mode,
        "seed": args.seed,
        "ratios": {"train": args.train, "val": args.val, "test": args.test},
        "splits": {},
    }

    for split, paths in split_paths.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        rel_list: list[str] = []
        for img in paths:
            if images_root.is_dir():
                try:
                    rel = img.relative_to(images_root)
                except ValueError:
                    rel = Path(img.name)
            else:
                rel = Path(img.name)
            dst_img = out / "images" / split / rel
            dst_img.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, dst_img)

            src_label = labels_root / rel.with_suffix(".txt")
            dst_label = out / "labels" / split / rel.with_suffix(".txt")
            dst_label.parent.mkdir(parents=True, exist_ok=True)
            if src_label.exists():
                shutil.copy2(src_label, dst_label)
            else:
                dst_label.write_text("", encoding="utf-8")
                missing_labels += 1
            rel_list.append(f"images/{split}/{rel.as_posix()}")

        split_txt = out / "splits" / f"{split}.txt"
        split_txt.parent.mkdir(parents=True, exist_ok=True)
        split_txt.write_text("\n".join(rel_list) + "\n", encoding="utf-8")
        manifest["splits"][split] = {"images": len(paths), "list": str(split_txt)}

    manifest["missing_labels_created_empty"] = missing_labels
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def cmd_stats(args: argparse.Namespace) -> None:
    images = list_images(Path(args.images))
    labels_root = Path(args.labels)
    counts: Counter[int] = Counter()
    areas: list[float] = []
    widths: list[float] = []
    heights: list[float] = []
    negative_images = 0
    missing_labels = 0
    bad_lines = 0

    images_root = Path(args.images)
    for img in images:
        if images_root.is_dir():
            try:
                rel = img.relative_to(images_root)
            except ValueError:
                rel = Path(img.name)
        else:
            rel = Path(img.name)
        label = labels_root / rel.with_suffix(".txt")
        if not label.exists():
            missing_labels += 1
            continue
        lines = [ln.strip() for ln in label.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            negative_images += 1
            continue
        for ln in lines:
            parts = ln.split()
            if len(parts) < 5:
                bad_lines += 1
                continue
            try:
                cls = int(float(parts[0]))
                w = float(parts[3])
                h = float(parts[4])
            except ValueError:
                bad_lines += 1
                continue
            counts[cls] += 1
            widths.append(w)
            heights.append(h)
            areas.append(w * h)

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    payload = {
        "images": len(images),
        "instances": sum(counts.values()),
        "per_class": {CLASS_NAMES.get(k, str(k)): v for k, v in sorted(counts.items())},
        "negative_images": negative_images,
        "missing_labels": missing_labels,
        "bad_lines": bad_lines,
        "bbox_norm": {
            "width_mean": mean(widths),
            "height_mean": mean(heights),
            "area_mean": mean(areas),
            "area_min": min(areas) if areas else 0.0,
            "area_max": max(areas) if areas else 0.0,
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("split")
    sp.add_argument("--images", required=True)
    sp.add_argument("--labels", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--group-regex", default=None)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--clean", action="store_true", help="удалить старые images/labels/splits перед сплитом")
    sp.add_argument("--train", type=float, default=0.70)
    sp.add_argument("--val", type=float, default=0.15)
    sp.add_argument("--test", type=float, default=0.15)
    sp.set_defaults(func=cmd_split)

    st = sub.add_parser("stats")
    st.add_argument("--images", required=True)
    st.add_argument("--labels", required=True)
    st.add_argument("--out", required=True)
    st.set_defaults(func=cmd_stats)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
