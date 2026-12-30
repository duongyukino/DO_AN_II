import argparse
import os
from pathlib import Path
import shutil

import torch
from ultralytics import RTDETR, YOLO

MODEL_REGISTRY = {
    "yolov5su": ("yolo", "yolov5su.pt", "yolov5su_opixray_best.pt"),
    "yolov8s": ("yolo", "yolov8s.pt", "yolov8s_opixray_best.pt"),
    "rtdetr-l": ("rtdetr", "rtdetr-l.pt", "rtdetr_l_opixray_best.pt"),
    "rtdetr-x": ("rtdetr", "rtdetr-x.pt", "rtdetr_x_opixray_best.pt"),
}


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện YOLOv5su / RT-DETR trên OPIXray.")
    parser.add_argument(
        "--arch",
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Kiến trúc cần huấn luyện",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/detection_yolo/opixray.yaml"),
        help="Đường dẫn tới tệp data.yaml / opixray.yaml",
    )
    parser.add_argument("--weights", type=str, default=None, help="Ghi đè tệp pretrained/resume")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=None)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=str, default="runs/detect_opixray")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/checkpoints/detection"),
    )
    parser.add_argument("--eval-test", action="store_true", help="Chạy val() trên split test sau khi train")
    args = parser.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    device = resolve_device(args.device)
    family, default_weights, out_filename = MODEL_REGISTRY[args.arch]
    init_weights = args.weights or default_weights
    run_name = args.name or f"{args.arch}_opixray"

    # Trên macOS MPS nên tắt AMP để tránh NaN ở bước loss của RT-DETR và giới hạn workers
    use_amp = device not in ("mps", "cpu")
    workers = min(args.workers, 2) if device == "mps" else args.workers

    print(
        f"Huấn luyện {args.arch} ({init_weights}) | device={device} | "
        f"imgsz={args.imgsz} | epochs={args.epochs} | batch={args.batch} | amp={use_amp}"
    )

    model = RTDETR(init_weights) if family == "rtdetr" else YOLO(init_weights)

    train_kwargs = dict(
        data=str(args.data.resolve()),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=device,
        workers=workers,
        seed=args.seed,
        patience=args.patience,
        amp=use_amp,
        project=args.project,
        name=run_name,
        exist_ok=True,
        cos_lr=True,
        # Ảnh X-quang không có khái niệm lật ngược trọng lực như ảnh tự nhiên, nhưng flip ngang/dọc nhẹ vẫn hợp lệ;
        # tắt HSV mạnh để không làm sai lệch mã màu vật liệu năng lượng kép (Cam/Lục/Xanh lam).
        hsv_h=0.0,
        hsv_s=0.1,
        hsv_v=0.15,
        mosaic=0.5 if family == "yolo" else 0.0,
    )
    if args.lr0 is not None:
        train_kwargs["lr0"] = args.lr0

    results = model.train(**train_kwargs)
    save_dir = Path(getattr(results, "save_dir", Path(args.project) / run_name))
    best_pt = save_dir / "weights" / "best.pt"

    if best_pt.is_file():
        args.out_dir.mkdir(parents=True, exist_ok=True)
        dst = args.out_dir / out_filename
        shutil.copy2(best_pt, dst)
        print(f"Đã lưu trọng số tốt nhất tại: {dst}")

        if args.eval_test:
            best_model = RTDETR(str(dst)) if family == "rtdetr" else YOLO(str(dst))
            metrics = best_model.val(
                data=str(args.data.resolve()),
                split="test",
                imgsz=args.imgsz,
                device=device,
                workers=workers,
            )
            print(
                f"[TEST {args.arch}] mAP@0.5={metrics.box.map50:.4f} | "
                f"mAP@0.5:0.95={metrics.box.map:.4f}"
            )
    else:
        print(f"Cảnh báo: Không tìm thấy {best_pt}")


if __name__ == "__main__":
    main()