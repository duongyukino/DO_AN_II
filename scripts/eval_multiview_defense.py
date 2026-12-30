import argparse
import csv
import gc
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

import run_benchmark as rb
from phys_adv.detectors import YOLODetectorAdapter
from phys_adv.defense.transforms import HaarWaveletTransform, LogAttenuationTransform
from phys_adv.defense.ensemble import TransformedDetectorAdapter, DefenseEnsembleAdapter


@torch.no_grad()
def run_inference_with_meta(adapter, imgs_cpu: List[torch.Tensor], device: torch.device, batch_size: int = 8):
    outputs = []
    for i in range(0, len(imgs_cpu), batch_size):
        batch = torch.stack(imgs_cpu[i : i + batch_size]).to(device)
        dets = adapter.predict_detections(batch)
        for d in dets:
            item = {
                "boxes": d["boxes"].detach().cpu().float(),
                "scores": d["scores"].detach().cpu().float(),
            }
            if "labels" in d and d["labels"] is not None:
                item["labels"] = d["labels"].detach().cpu().long()
            if "disagreement" in d and d["disagreement"] is not None:
                item["disagreement"] = d["disagreement"].detach().cpu().float()
            outputs.append(item)
    return outputs


def measure_inference_and_fps(adapter, imgs_cpu: List[torch.Tensor], device: torch.device, batch_size: int = 4):
    _ = run_inference_with_meta(adapter, imgs_cpu[:1], device, batch_size=1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    preds = run_inference_with_meta(adapter, imgs_cpu, device, batch_size=batch_size)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return preds, len(imgs_cpu) / max(dt, 1e-9)


def per_image_disagreement(preds: List[Dict], score_floor: float = 0.15) -> np.ndarray:
    vals = []
    for p in preds:
        if "disagreement" not in p or len(p["disagreement"]) == 0:
            vals.append(0.0)
            continue
        d = p["disagreement"].detach().cpu().numpy()
        s = p["scores"].detach().cpu().numpy()
        mask = (s >= score_floor) | (d >= 0.25)
        vals.append(float(d[mask].max()) if mask.any() else 0.0)
    return np.asarray(vals, dtype=np.float32)


def compute_auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return 0.5
    diff = pos_scores[:, None] - neg_scores[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / diff.size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/processed/detection_yolo_full/opixray_full.yaml")
    parser.add_argument("--ckpt-dir", type=str, default="artifacts/checkpoints/detection")
    parser.add_argument("--out-dir", type=str, default="artifacts/defense_results")
    parser.add_argument("--num-images", type=int, default=50)
    parser.add_argument("--shape", type=str, default="bezier_wire")
    parser.add_argument("--material", type=str, default="iron_heavy_metal")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--eot-samples", type=int, default=2)
    parser.add_argument("--num-restarts", type=int, default=1)
    parser.add_argument("--max-area", type=float, default=0.012)
    parser.add_argument("--static-batch", type=int, default=4)
    parser.add_argument("--adaptive-batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rb.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_samples = rb.load_test_samples(args.data)
    samples = rb.select_stratified(all_samples, args.num_images, seed=args.seed)
    imgs_cpu = [rb.load_image_tensor(Path(s["path"]), 640) for s in samples]

    # Nạp 3 nhánh YOLOv8s trên 3 miền biểu diễn: Spatial, Haar Wavelet, Log Beer-Lambert
    ad_spatial = YOLODetectorAdapter(
        YOLO(str(ckpt_dir / "yolov8s_opixray_best.pt")).model.to(device), yolo_format="yolov8"
    )
    ad_wav_raw = YOLODetectorAdapter(
        YOLO(str(ckpt_dir / "yolov8s_wavelet_best.pt")).model.to(device), yolo_format="yolov8"
    )
    ad_log_raw = YOLODetectorAdapter(
        YOLO(str(ckpt_dir / "yolov8s_log_best.pt")).model.to(device), yolo_format="yolov8"
    )

    ad_wav = TransformedDetectorAdapter(ad_wav_raw, HaarWaveletTransform(mode="denoise", threshold=0.05).to(device))
    ad_log = TransformedDetectorAdapter(ad_log_raw, LogAttenuationTransform(eps=1e-3).to(device))

    print(">>> Sinh mẫu tấn công TĨNH trên YOLOv8s Spatial...", flush=True)
    static_adv_imgs, _ = rb.generate_adv_dataset(
        adapter=ad_spatial,
        imgs_cpu=imgs_cpu,
        samples=samples,
        shape_type=args.shape,
        material_name=args.material,
        device=device,
        batch_size=args.static_batch,
        steps=args.steps,
        eot_samples=args.eot_samples,
        num_restarts=args.num_restarts,
        max_area=args.max_area,
    )

    configs = [
        ("Baseline: YOLOv8s (Spatial Only)", ad_spatial, None),
        ("Single View: YOLOv8s-Wavelet", ad_wav, None),
        ("Single View: YOLOv8s-LogBeerLambert", ad_log, None),
        (
            "Defense C1: Multi-View WBF (Spatial+Wav+Log)",
            DefenseEnsembleAdapter(
                [ad_spatial, ad_wav, ad_log],
                weights=[1.0, 1.0, 1.0],
                label_offsets=[0, 0, 0],
                mode="wbf",
                iou_thr=0.55,
                skip_box_thr=0.05,
            ),
            "mv_all3",
        ),
        (
            "Defense C2: Multi-View OR-rule (Spatial+Wav+Log)",
            DefenseEnsembleAdapter(
                [ad_spatial, ad_wav, ad_log],
                weights=[1.0, 1.0, 1.0],
                label_offsets=[0, 0, 0],
                mode="or",
                iou_thr=0.55,
                skip_box_thr=0.05,
            ),
            "mv_all3",
        ),
    ]

    adaptive_cache = {}
    rows = []

    for name, adapter, adapt_key in configs:
        print(f"\n--- Đang đánh giá: {name} ---", flush=True)
        clean_preds, fps = measure_inference_and_fps(adapter, imgs_cpu, device, batch_size=4)
        m_clean = rb.evaluate_metrics(clean_preds, samples, label_offset=0, conf_thresh=0.25)

        static_preds = run_inference_with_meta(adapter, static_adv_imgs, device, batch_size=4)
        m_static = rb.evaluate_metrics(static_preds, samples, label_offset=0, conf_thresh=0.25)
        static_asr = rb.compute_asr(m_clean["gt_detected_flags"], m_static["gt_detected_flags"])

        d_clean_arr = per_image_disagreement(clean_preds)
        d_static_arr = per_image_disagreement(static_preds)
        dis_clean = float(d_clean_arr.mean())
        dis_static = float(d_static_arr.mean())
        dis_auroc = compute_auroc(d_clean_arr, d_static_arr) if adapt_key is not None else np.nan

        adaptive_asr = np.nan
        adaptive_map50 = np.nan
        dis_adapt = np.nan

        if adapt_key is not None:
            if adapt_key not in adaptive_cache:
                print(f"    -> Chạy Adaptive EOT-PGD xuyên qua 3 miền biến đổi '{adapt_key}'...", flush=True)
                t_ad = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
                adapt_adv_imgs, adapt_areas = rb.generate_adv_dataset(
                    adapter=adapter,
                    imgs_cpu=imgs_cpu,
                    samples=samples,
                    shape_type=args.shape,
                    material_name=args.material,
                    device=device,
                    batch_size=args.adaptive_batch,
                    steps=args.steps,
                    eot_samples=args.eot_samples,
                    num_restarts=args.num_restarts,
                    max_area=args.max_area,
                )
                adaptive_cache[adapt_key] = (adapt_adv_imgs, adapt_areas)
                print(
                    f"    -> Xong Adaptive Attack ({time.perf_counter()-t_ad:.1f}s) | area={np.mean(adapt_areas):.2f}%",
                    flush=True,
                )
            else:
                print(f"    -> Tái sử dụng mẫu Adaptive của '{adapt_key}'.", flush=True)

            adapt_adv_imgs, _ = adaptive_cache[adapt_key]
            adapt_preds = run_inference_with_meta(adapter, adapt_adv_imgs, device, batch_size=4)
            m_adapt = rb.evaluate_metrics(adapt_preds, samples, label_offset=0, conf_thresh=0.25)
            adaptive_asr = rb.compute_asr(m_clean["gt_detected_flags"], m_adapt["gt_detected_flags"])
            adaptive_map50 = m_adapt["map50"]
            dis_adapt = float(per_image_disagreement(adapt_preds).mean())
        elif name.startswith("Baseline:"):
            adaptive_asr = static_asr
            adaptive_map50 = m_static["map50"]

        row = {
            "method": name,
            "clean_map50": round(m_clean["map50"], 2),
            "clean_precision": round(m_clean["precision"], 2),
            "clean_recall": round(m_clean["recall"], 2),
            "static_adv_map50": round(m_static["map50"], 2),
            "static_asr": round(static_asr, 2),
            "adaptive_adv_map50": "" if np.isnan(adaptive_map50) else round(adaptive_map50, 2),
            "adaptive_asr": "" if np.isnan(adaptive_asr) else round(adaptive_asr, 2),
            "disagree_clean": round(dis_clean, 3),
            "disagree_static": round(dis_static, 3),
            "disagree_adaptive": "" if np.isnan(dis_adapt) else round(dis_adapt, 3),
            "disagree_auroc": "" if np.isnan(dis_auroc) else round(dis_auroc, 3),
            "fps": round(fps, 2),
        }
        rows.append(row)
        print(
            f"    [TÓM TẮT] Clean mAP@50={row['clean_map50']:5.2f}% (P={row['clean_precision']:5.2f}%, R={row['clean_recall']:5.2f}%) | "
            f"Static ASR={row['static_asr']:5.2f}% | Adaptive ASR={str(row['adaptive_asr']):>6}% | "
            f"Disagree(C/S/A)={row['disagree_clean']:.3f}/{row['disagree_static']:.3f}/{row['disagree_adaptive']} | FPS={row['fps']:.1f}",
            flush=True,
        )

    csv_path = out_dir / "defense_phase2_multiview.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n>>> Đã lưu bảng kết quả Multi-View tại: {csv_path}\n", flush=True)
    print(csv_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
