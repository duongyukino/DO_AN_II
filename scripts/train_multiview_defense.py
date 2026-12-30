import argparse
import os
import shutil
import sys
import time
from pathlib import Path
import yaml
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.functional as TF

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
if Path("/kaggle/working/py_pkgs").exists():
    sys.path.insert(0, "/kaggle/working/py_pkgs")

from ultralytics import YOLO
from phys_adv.defense.transforms import HaarWaveletTransform, LogAttenuationTransform

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def resolve_split_dirs(yaml_path: Path, split_key: str):
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()

    # Giữ đường dẫn gốc trước khi resolve để đổi images -> labels an toàn với symlink
    raw_img_dir = root / cfg[split_key]
    parts = list(raw_img_dir.parts)
    if "images" in parts:
        idx = len(parts) - 1 - parts[::-1].index("images")
        parts[idx] = "labels"
        raw_lbl_dir = Path(*parts)
    else:
        raw_lbl_dir = raw_img_dir.parent / "labels"

    img_dir = raw_img_dir.resolve()
    lbl_dir = raw_lbl_dir.resolve()
    assert img_dir.exists(), f"Không tìm thấy thư mục ảnh: {raw_img_dir} (resolved: {img_dir})"
    assert lbl_dir.exists(), f"Không tìm thấy thư mục nhãn: {raw_lbl_dir} (resolved: {lbl_dir})"
    return cfg, img_dir, lbl_dir


def save_rgb_tensor(out_t: torch.Tensor, dst_path: Path):
    arr = (out_t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    kwargs = {"quality": 95} if dst_path.suffix.lower() in {".jpg", ".jpeg"} else {}
    Image.fromarray(arr).save(dst_path, **kwargs)


@torch.no_grad()
def build_transformed_dataset(
    src_yaml: Path,
    dst_root: Path,
    transform: torch.nn.Module,
    view_name: str,
    device: torch.device,
    batch_size: int = 32,
) -> Path:
    transform = transform.to(device).eval()
    dst_root.mkdir(parents=True, exist_ok=True)
    out_yaml = dst_root / f"opixray_{view_name}.yaml"

    cfg_ref = None
    for split in ("train", "val", "test"):
        cfg, src_img_dir, src_lbl_dir = resolve_split_dirs(src_yaml, split)
        cfg_ref = cfg
        dst_img_dir = dst_root / "images" / split
        dst_lbl_dir = dst_root / "labels" / split

        # Tạo đủ cả thư mục cha cho images và labels trước khi symlink
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.parent.mkdir(parents=True, exist_ok=True)

        if dst_lbl_dir.exists() or dst_lbl_dir.is_symlink():
            if dst_lbl_dir.is_symlink() or dst_lbl_dir.is_file():
                dst_lbl_dir.unlink()
            else:
                shutil.rmtree(dst_lbl_dir)
        os.symlink(src_lbl_dir, dst_lbl_dir)

        img_files = sorted([p for p in src_img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
        existing = len([p for p in dst_img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
        if existing == len(img_files) and existing > 0:
            print(f"[{view_name}] Split '{split}' đã đủ {existing} ảnh, bỏ qua.", flush=True)
            continue

        t0 = time.time()
        for i in range(0, len(img_files), batch_size):
            batch_paths = img_files[i : i + batch_size]
            tensors, orig_sizes = [], []
            for p in batch_paths:
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    orig_sizes.append(rgb.size)
                    tensors.append(TF.to_tensor(rgb))

            if len(set(orig_sizes)) == 1:
                x = torch.stack(tensors).to(device)
                y = transform(x).clamp(0.0, 1.0).cpu()
                for p, out_t in zip(batch_paths, y):
                    save_rgb_tensor(out_t, dst_img_dir / p.name)
            else:
                for p, t_single in zip(batch_paths, tensors):
                    y_s = transform(t_single.unsqueeze(0).to(device))[0].clamp(0.0, 1.0).cpu()
                    save_rgb_tensor(y_s, dst_img_dir / p.name)

        print(f"[{view_name}] Xong split '{split}': {len(img_files)} ảnh ({time.time()-t0:.1f}s)", flush=True)

    new_cfg = {
        "path": str(dst_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": cfg_ref["nc"],
        "names": cfg_ref["names"],
    }
    out_yaml.write_text(yaml.safe_dump(new_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_yaml


def pick_base_weights() -> str:
    candidates = [
        Path("/kaggle/working/weights/yolov8s.pt"),
        PROJECT_DIR / "yolov8s.pt",
        PROJECT_DIR / "artifacts/checkpoints/detection/yolov8s_opixray_best.pt",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return "yolov8s.pt"


def train_branch(view_name: str, data_yaml: Path, epochs: int, batch: int):
    base_w = pick_base_weights()
    t_start = time.time()
    print(
        f">>> [{view_name}] Bắt đầu train YOLOv8s | init={Path(base_w).name} | epochs={epochs} | batch={batch}",
        flush=True,
    )

    def on_epoch_end(trainer):
        ep = trainer.epoch + 1
        tot = trainer.epochs
        elapsed = time.time() - t_start
        eta = (elapsed / ep) * (tot - ep)
        m = trainer.metrics or {}
        p = m.get("metrics/precision(B)", 0.0) * 100
        r = m.get("metrics/recall(B)", 0.0) * 100
        m50 = m.get("metrics/mAP50(B)", 0.0) * 100
        print(
            f"[{view_name} | Ep {ep:2d}/{tot}] elapsed={elapsed/60:4.1f}m | eta={eta/60:4.1f}m | "
            f"P={p:5.2f}% | R={r:5.2f}% | mAP@50={m50:5.2f}%",
            flush=True,
        )

    model = YOLO(base_w)
    model.add_callback("on_fit_epoch_end", on_epoch_end)
    run_name = f"yolov8s_{view_name}_opixray"
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        patience=8,
        imgsz=640,
        batch=batch,
        device=0 if torch.cuda.is_available() else "cpu",
        optimizer="auto",
        cos_lr=True,
        close_mosaic=8,
        amp=True,
        workers=2,
        cache=False,
        project=str(PROJECT_DIR / "runs/detect"),
        name=run_name,
        exist_ok=True,
        plots=False,
        verbose=False,
        seed=42,
    )

    best_pt = PROJECT_DIR / f"runs/detect/{run_name}/weights/best.pt"
    assert best_pt.exists(), f"[{view_name}] Không tìm thấy {best_pt}"
    dst_ckpt = PROJECT_DIR / f"artifacts/checkpoints/detection/yolov8s_{view_name}_best.pt"
    shutil.copy2(best_pt, dst_ckpt)

    eval_m = YOLO(str(dst_ckpt)).val(
        data=str(data_yaml),
        split="test",
        imgsz=640,
        batch=16,
        device=0 if torch.cuda.is_available() else "cpu",
        verbose=False,
    )
    print(
        f">>> [{view_name}] TEST (1776 ảnh) | mAP@50={eval_m.box.map50*100:.2f}% | "
        f"mAP@50-95={eval_m.box.map*100:.2f}% | P={eval_m.box.mp*100:.2f}% | R={eval_m.box.mr*100:.2f}%",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["prepare", "train"], required=True)
    parser.add_argument("--view", choices=["wavelet", "log", "all"], default="all")
    parser.add_argument("--src-yaml", type=str, default="data/processed/detection_yolo_full/opixray_full.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    src_yaml = PROJECT_DIR / args.src_yaml
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.mode == "prepare":
        free_gb = shutil.disk_usage("/kaggle/working").free / 1e9
        print(f">>> Dung lượng trống /kaggle/working: {free_gb:.1f} GB", flush=True)
        if args.view in ("wavelet", "all"):
            build_transformed_dataset(
                src_yaml,
                PROJECT_DIR / "data/processed/detection_yolo_wavelet",
                HaarWaveletTransform(mode="denoise", threshold=0.05),
                "wavelet",
                device,
            )
        if args.view in ("log", "all"):
            build_transformed_dataset(
                src_yaml,
                PROJECT_DIR / "data/processed/detection_yolo_log",
                LogAttenuationTransform(eps=1e-3),
                "log",
                device,
            )
    else:
        yaml_path = PROJECT_DIR / f"data/processed/detection_yolo_{args.view}/opixray_{args.view}.yaml"
        train_branch(args.view, yaml_path, args.epochs, args.batch)


if __name__ == "__main__":
    main()
