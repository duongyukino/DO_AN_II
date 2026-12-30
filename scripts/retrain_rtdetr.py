import os
import shutil
from pathlib import Path
import torch
from ultralytics import RTDETR

def main():
    n_gpu = torch.cuda.device_count()
    device = "0,1" if n_gpu >= 2 else ("0" if n_gpu == 1 else "cpu")
    batch = 16 if n_gpu >= 2 else 8
    print(f">>> Bắt đầu train RT-DETR-L | GPUs={n_gpu} (device={device}) | batch={batch}", flush=True)

    model = RTDETR("rtdetr-l.pt")
    model.train(
        data="/kaggle/working/project/data/processed/detection_yolo_full/opixray_full.yaml",
        epochs=35,
        patience=10,
        imgsz=640,
        batch=batch,
        device=device,
        optimizer="AdamW",
        lr0=1e-4,
        lrf=0.01,
        weight_decay=1e-4,
        warmup_epochs=3.0,
        cos_lr=True,
        mosaic=0.5,
        close_mosaic=10,
        amp=True,
        workers=4,
        cache=False,
        project="/kaggle/working/project/runs/detect",
        name="rtdetr_l_opixray_full",
        exist_ok=True,
        plots=True,
        seed=42,
    )

    best_pt = Path("/kaggle/working/project/runs/detect/rtdetr_l_opixray_full/weights/best.pt")
    assert best_pt.exists(), "Không tìm thấy best.pt sau khi train!"

    ckpt_dir = Path("/kaggle/working/project/artifacts/checkpoints/detection")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dst_ckpt = ckpt_dir / "rtdetr_l_opixray_best.pt"
    shutil.copy2(best_pt, dst_ckpt)
    shutil.copy2(best_pt, Path("/kaggle/working/rtdetr_l_opixray_best.pt"))
    print(f">>> Đã lưu checkpoint mới tại: {dst_ckpt} và /kaggle/working/rtdetr_l_opixray_best.pt", flush=True)

    print(">>> Đánh giá nhanh trên toàn bộ tập test (1776 ảnh)...", flush=True)
    eval_model = RTDETR(str(dst_ckpt))
    metrics = eval_model.val(
        data="/kaggle/working/project/data/processed/detection_yolo_full/opixray_full.yaml",
        split="test",
        imgsz=640,
        batch=8,
        device="0",
    )
    print(f">>> TEST RT-DETR-L | mAP@50={metrics.box.map50*100:.2f}% | mAP@50-95={metrics.box.map*100:.2f}% | P={metrics.box.mp*100:.2f}% | R={metrics.box.mr*100:.2f}%", flush=True)

if __name__ == "__main__":
    main()
