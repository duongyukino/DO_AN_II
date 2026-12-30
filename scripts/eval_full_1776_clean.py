import csv
import gc
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ["MPLBACKEND"] = "Agg"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "scripts"))
if Path("/kaggle/working/py_pkgs").exists():
    sys.path.insert(0, "/kaggle/working/py_pkgs")

import run_benchmark as rb
from phys_adv.detectors import YOLODetectorAdapter
from phys_adv.defense.transforms import HaarWaveletTransform, LogAttenuationTransform
from phys_adv.defense.ensemble import TransformedDetectorAdapter, DefenseEnsembleAdapter
from phys_adv.defense.pres_utils import (
    CalibratedDefenseEnsembleAdapter,
    run_inference_with_meta,
    load_class_names,
    compute_per_class_ap50,
)


@torch.no_grad()
def infer_streaming(adapter, samples: List[Dict], device: torch.device, img_size: int = 640, batch_size: int = 8):
    outputs = []
    for i in range(0, len(samples), batch_size):
        chunk = samples[i : i + batch_size]
        batch = torch.stack([rb.load_image_tensor(Path(s["path"]), img_size) for s in chunk]).to(device)
        dets = adapter.predict_detections(batch)
        for d in dets:
            item = {
                "boxes": d["boxes"].detach().cpu().float(),
                "scores": d["scores"].detach().cpu().float(),
            }
            if "labels" in d and d["labels"] is not None:
                item["labels"] = d["labels"].detach().cpu().long()
            outputs.append(item)
    return outputs


@torch.no_grad()
def measure_pure_gpu_fps(adapter, buffer_imgs: List[torch.Tensor], device: torch.device, batch_size: int = 4) -> float:
    _ = run_inference_with_meta(adapter, buffer_imgs[:2], device, batch_size=2)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = run_inference_with_meta(adapter, buffer_imgs, device, batch_size=batch_size)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return len(buffer_imgs) / max(dt, 1e-9)


def main():
    rb.set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yaml_path = "data/processed/detection_yolo_full/opixray_full.yaml"
    ckpt_dir = PROJECT_DIR / "artifacts/checkpoints/detection"
    out_dir = PROJECT_DIR / "artifacts/presentation_kit"
    out_dir.mkdir(parents=True, exist_ok=True)

    class_names = load_class_names(yaml_path)
    samples = rb.load_test_samples(yaml_path)
    assert len(samples) > 0, f"Không nạp được ảnh test từ {yaml_path}"
    print(f">>> Đang đánh giá toàn bộ tập test OPIXray: {len(samples)} ảnh | 5 lớp: {class_names}", flush=True)

    fps_buf = [rb.load_image_tensor(Path(s["path"]), 640) for s in samples[:100]]

    ad_v8 = rb.load_adapter("YOLOv8s", ckpt_dir, device)
    ad_rt = rb.load_adapter("RT-DETR-L", ckpt_dir, device)
    ad_wav = TransformedDetectorAdapter(
        YOLODetectorAdapter(YOLO(str(ckpt_dir / "yolov8s_wavelet_best.pt")).model.to(device), yolo_format="yolov8"),
        HaarWaveletTransform(mode="denoise", threshold=0.05).to(device),
    )
    ad_log = TransformedDetectorAdapter(
        YOLODetectorAdapter(YOLO(str(ckpt_dir / "yolov8s_log_best.pt")).model.to(device), yolo_format="yolov8"),
        LogAttenuationTransform(eps=1e-3).to(device),
    )

    models_to_eval = [
        ("Baseline: YOLOv8s", ad_v8, 0),
        ("Single: RT-DETR-L", ad_rt, 0),
        (
            "T1a: W-WBF (V8+RT)",
            CalibratedDefenseEnsembleAdapter(
                [ad_v8, ad_rt], weights=[1.0, 1.5], label_offsets=[0, 0],
                score_scales=None, mode="wbf", iou_thr=0.55, skip_box_thr=0.05,
            ),
            0,
        ),
        (
            "T1b: Cal-OR (V8+RT)",
            CalibratedDefenseEnsembleAdapter(
                [ad_v8, ad_rt], weights=[1.0, 1.5], label_offsets=[0, 0],
                score_scales=[0.95, 1.0], mode="or", iou_thr=0.55, skip_box_thr=0.05,
            ),
            0,
        ),
        (
            "C2: Multi-View OR",
            DefenseEnsembleAdapter(
                [ad_v8, ad_wav, ad_log], weights=[1.0, 1.0, 1.0], label_offsets=[0, 0, 0],
                mode="or", iou_thr=0.55, skip_box_thr=0.05,
            ),
            0,
        ),
        (
            "T2b: Multi-View Cal-OR",
            CalibratedDefenseEnsembleAdapter(
                [ad_v8, ad_wav, ad_log], weights=[1.5, 1.0, 0.6], label_offsets=[0, 0, 0],
                score_scales=[1.0, 0.80, 0.65], mode="or", iou_thr=0.55, skip_box_thr=0.05,
            ),
            0,
        ),
        (
            "T3b: Hybrid Cal-OR (V8+Wav+RT)",
            CalibratedDefenseEnsembleAdapter(
                [ad_v8, ad_wav, ad_rt], weights=[1.0, 0.7, 1.5], label_offsets=[0, 0, 0],
                score_scales=[0.95, 0.80, 1.0], mode="or", iou_thr=0.55, skip_box_thr=0.05,
            ),
            0,
        ),
    ]

    if (ckpt_dir / "fasterrcnn_opixray_best.pth").exists():
        ad_fr = rb.load_adapter("FasterRCNN", ckpt_dir, device)
        off_fr = rb.calibrate_label_offset(run_inference_with_meta(ad_fr, fps_buf[:10], device, batch_size=4), samples[:10])
        models_to_eval.insert(2, ("Single: Faster R-CNN", ad_fr, off_fr))

    rows = []
    csv_path = out_dir / "eval_full_1776_clean.csv"
    for name, adapter, lbl_off in models_to_eval:
        t0 = time.perf_counter()
        preds = infer_streaming(adapter, samples, device, img_size=640, batch_size=8)
        m = rb.evaluate_metrics(preds, samples, label_offset=lbl_off, conf_thresh=0.25)
        ap_cls = compute_per_class_ap50(preds, samples, len(class_names), label_offset=lbl_off)
        fps = measure_pure_gpu_fps(adapter, fps_buf, device, batch_size=4)

        row = {
            "method": name,
            "n_images": len(samples),
            "clean_map50": round(m["map50"], 2),
            "clean_precision": round(m["precision"], 2),
            "clean_recall": round(m["recall"], 2),
            "fps": round(fps, 2),
        }
        for c_id, cname in enumerate(class_names):
            row[f"AP50_{cname}"] = round(ap_cls[c_id], 2)
        rows.append(row)

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        cls_str = " | ".join([f"{cname}:{row[f'AP50_{cname}']:.1f}" for cname in class_names])
        print(
            f"[DONE {time.perf_counter()-t0:4.1f}s] {name:30s} | mAP@50={row['clean_map50']:5.2f}% "
            f"(P={row['clean_precision']:5.2f}%, R={row['clean_recall']:5.2f}%) | FPS={row['fps']:5.1f} | {cls_str}",
            flush=True,
        )
        del preds
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n>>> Đã lưu {csv_path}", flush=True)

    pick_names = [
        "Baseline: YOLOv8s",
        "T1a: W-WBF (V8+RT)",
        "T1b: Cal-OR (V8+RT)",
        "T2b: Multi-View Cal-OR",
        "T3b: Hybrid Cal-OR (V8+Wav+RT)",
    ]
    picked = [r for r in rows if r["method"] in pick_names]
    colors = ["#5C6B73", "#2563EB", "#DC2626", "#16A34A", "#7C3AED"]

    fig, ax = plt.subplots(figsize=(12.2, 4.9), dpi=300)
    fig.patch.set_facecolor("white")
    x = np.arange(len(class_names) + 1)
    w = 0.16
    xlabels = [c.replace("_", "\n") for c in class_names] + ["Overall\nmAP@50"]

    for i, r in enumerate(picked):
        vals = [r[f"AP50_{c}"] for c in class_names] + [r["clean_map50"]]
        offset = (i - (len(picked) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, width=w, label=r["method"], color=colors[i % len(colors)])
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=6.8, rotation=90)

    ax.set_title(f"Full Test Set Evaluation (N = {len(samples)} OPIXray Images): Per-Class AP@50 & Overall mAP@50", fontweight="bold", pad=10)
    ax.set_ylabel("AP@50 / mAP@50 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=9.0)
    ax.set_ylim(55, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=8.4)

    plt.tight_layout()
    fig.savefig(out_dir / "fig3a_clean_1776_per_class.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("    [SAVED] fig3a_clean_1776_per_class.png", flush=True)


if __name__ == "__main__":
    main()
