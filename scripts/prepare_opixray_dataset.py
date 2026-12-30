import argparse
from collections import defaultdict
import os
from pathlib import Path
import random
import shutil
from typing import Dict, List, Tuple

from PIL import Image
import yaml

DEFAULT_CLASSES = [
    "Folding_Knife",
    "Straight_Knife",
    "Scissor",
    "Utility_Knife",
    "Multi-tool_Knife",
]


def norm_class_key(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def resolve_class_names(ref_yolo: str | None) -> List[str]:
    if not ref_yolo:
        return list(DEFAULT_CLASSES)
    from ultralytics import YOLO

    names_map = YOLO(ref_yolo).names
    if isinstance(names_map, dict):
        return [names_map[k] for k in sorted(names_map.keys())]
    return list(names_map)


def parse_opixray_annotation(
    ann_path: Path,
    img_w: int,
    img_h: int,
    class_to_id: Dict[str, int],
) -> List[Tuple[int, float, float, float, float]]:
    """Đọc tệp nhãn gốc OPIXray: `<filename> <class_name> <xmin> <ymin> <xmax> <ymax>`."""
    yolo_lines: List[Tuple[int, float, float, float, float]] = []
    if not ann_path.is_file():
        return yolo_lines

    for raw in ann_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if len(parts) < 6:
            continue
        cls_raw = " ".join(parts[1:-4])
        key = norm_class_key(cls_raw)
        if key not in class_to_id:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in parts[-4:]]
        except ValueError:
            continue

        x1 = max(0.0, min(x1, float(img_w)))
        y1 = max(0.0, min(y1, float(img_h)))
        x2 = max(0.0, min(x2, float(img_w)))
        y2 = max(0.0, min(y2, float(img_h)))
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 1.0 or bh <= 1.0:
            continue

        cx = (x1 + 0.5 * bw) / img_w
        cy = (y1 + 0.5 * bh) / img_h
        yolo_lines.append((class_to_id[key], cx, cy, bw / img_w, bh / img_h))
    return yolo_lines


def collect_split(
    img_dir: Path,
    ann_dir: Path,
    class_to_id: Dict[str, int],
) -> List[Tuple[Path, List[Tuple[int, float, float, float, float]]]]:
    samples: List[Tuple[Path, List[Tuple[int, float, float, float, float]]]] = []
    img_paths = sorted(
        p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    for img_path in img_paths:
        ann_path = ann_dir / f"{img_path.stem}.txt"
        with Image.open(img_path) as im:
            w, h = im.size
        boxes = parse_opixray_annotation(ann_path, w, h, class_to_id)
        if boxes:
            samples.append((img_path.resolve(), boxes))
    return samples


def stratified_split(
    samples: List[Tuple[Path, List[Tuple[int, float, float, float, float]]]],
    val_ratio: float,
    seed: int,
) -> Tuple[list, list]:
    rng = random.Random(seed)
    by_class: Dict[int, list] = defaultdict(list)
    for item in samples:
        primary_cls = item[1][0][0]
        by_class[primary_cls].append(item)

    train_items, val_items = [], []
    for cls_id in sorted(by_class.keys()):
        group = by_class[cls_id]
        rng.shuffle(group)
        n_val = max(1, int(round(len(group) * val_ratio)))
        val_items.extend(group[:n_val])
        train_items.extend(group[n_val:])
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


def export_split(
    samples: List[Tuple[Path, List[Tuple[int, float, float, float, float]]]],
    out_root: Path,
    split_name: str,
    copy_images: bool,
) -> None:
    img_out = out_root / "images" / split_name
    lbl_out = out_root / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    for img_path, boxes in samples:
        dst_img = img_out / img_path.name
        if dst_img.exists() or dst_img.is_symlink():
            dst_img.unlink()
        if copy_images:
            shutil.copy2(img_path, dst_img)
        else:
            os.symlink(img_path, dst_img)

        lbl_path = lbl_out / f"{img_path.stem}.txt"
        lines = [
            f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
            for cls_id, cx, cy, bw, bh in boxes
        ]
        lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuyển đổi OPIXray sang chuẩn YOLO đồng nhất.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/OPIXray"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/detection_yolo"))
    parser.add_argument(
        "--ref-yolo",
        type=str,
        default="./artifacts/checkpoints/detection/yolov8s_opixray_best.pt",
        help="Checkpoint YOLO tham chiếu để giữ nguyên thứ tự lớp 0..4",
    )
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Sao chép ảnh thay vì tạo symlink (nên bật khi chạy trên Google Drive/Colab)",
    )
    args = parser.parse_args()

    ref_path = args.ref_yolo if args.ref_yolo and Path(args.ref_yolo).is_file() else None
    class_names = resolve_class_names(ref_path)
    class_to_id = {norm_class_key(name): idx for idx, name in enumerate(class_names)}
    print(f"Danh sách lớp đồng bộ ({len(class_names)}): {class_names}")

    train_all = collect_split(
        args.raw_dir / "train" / "train_image",
        args.raw_dir / "train" / "train_annotation",
        class_to_id,
    )
    test_samples = collect_split(
        args.raw_dir / "test" / "test_image",
        args.raw_dir / "test" / "test_annotation",
        class_to_id,
    )
    train_samples, val_samples = stratified_split(train_all, args.val_ratio, args.seed)

    out_dir = args.out_dir.resolve()
    export_split(train_samples, out_dir, "train", copy_images=args.copy_images)
    export_split(val_samples, out_dir, "val", copy_images=args.copy_images)
    export_split(test_samples, out_dir, "test", copy_images=args.copy_images)

    yaml_cfg = {
        "path": str(out_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_names),
        "names": {i: name for i, name in enumerate(class_names)},
    }
    yaml_path = out_dir / "opixray.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_cfg, f, sort_keys=False, allow_unicode=True)

    print(
        f"Hoàn tất xuất dữ liệu tại {out_dir}: "
        f"train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}"
    )
    print(f"Tệp cấu hình: {yaml_path}")


if __name__ == "__main__":
    main()