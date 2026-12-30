import csv
import gc
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["MPLBACKEND"] = "Agg"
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
from phys_adv.baggage_mask import extract_baggage_region
from phys_adv.defense.transforms import HaarWaveletTransform, LogAttenuationTransform
from phys_adv.defense.ensemble import TransformedDetectorAdapter, DefenseEnsembleAdapter
from phys_adv.defense.pres_utils import (
    CalibratedDefenseEnsembleAdapter,
    run_inference_with_meta,
    per_image_disagreement,
    compute_roc_and_auroc,
)


def measure_white_bleed(imgs_clean: List[torch.Tensor], imgs_adv: List[torch.Tensor], raw_masks: torch.Tensor) -> float:
    bleeds = []
    for i in range(len(imgs_clean)):
        diff_m = (imgs_clean[i] - imgs_adv[i]).abs().mean(dim=0) > 0.01
        out_m = (raw_masks[i] < 0.5)
        bleeds.append(100.0 * float((diff_m & out_m).sum().item()) / max(int(diff_m.sum().item()), 1))
    return float(np.mean(bleeds))


@torch.no_grad()
def measure_fps(adapter, imgs_cpu: List[torch.Tensor], device: torch.device, batch_size: int = 4) -> float:
    _ = run_inference_with_meta(adapter, imgs_cpu[:2], device, batch_size=2)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = run_inference_with_meta(adapter, imgs_cpu, device, batch_size=batch_size)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return len(imgs_cpu) / max(time.perf_counter() - t0, 1e-9)


def evaluate_entry(
    phase: str,
    short: str,
    method: str,
    adapter,
    imgs_clean: List[torch.Tensor],
    imgs_static: List[torch.Tensor],
    imgs_adapt: List[torch.Tensor],
    samples: List[Dict],
    device: torch.device,
    bleed_pct: float,
    is_baseline: bool = False,
) -> Dict:
    c_preds = run_inference_with_meta(adapter, imgs_clean, device, batch_size=4)
    s_preds = run_inference_with_meta(adapter, imgs_static, device, batch_size=4)
    a_preds = s_preds if is_baseline else run_inference_with_meta(adapter, imgs_adapt, device, batch_size=4)

    mc = rb.evaluate_metrics(c_preds, samples, label_offset=0, conf_thresh=0.25)
    ms = rb.evaluate_metrics(s_preds, samples, label_offset=0, conf_thresh=0.25)
    ma = ms if is_baseline else rb.evaluate_metrics(a_preds, samples, label_offset=0, conf_thresh=0.25)

    s_asr = rb.compute_asr(mc["gt_detected_flags"], ms["gt_detected_flags"])
    a_asr = s_asr if is_baseline else rb.compute_asr(mc["gt_detected_flags"], ma["gt_detected_flags"])
    fps = measure_fps(adapter, imgs_clean, device, batch_size=4)

    if is_baseline:
        dc, ds, da, auroc_s, auroc_a = 0.0, 0.0, "", "", ""
    else:
        arr_c = per_image_disagreement(c_preds)
        arr_s = per_image_disagreement(s_preds)
        arr_a = per_image_disagreement(a_preds)
        dc = round(float(arr_c.mean()), 3)
        ds = round(float(arr_s.mean()), 3)
        da = round(float(arr_a.mean()), 3)
        auroc_s = round(compute_roc_and_auroc(arr_c, arr_s)[2], 3)
        auroc_a = round(compute_roc_and_auroc(arr_c, arr_a)[2], 3)

    row = {
        "phase": phase,
        "short": short,
        "method": method,
        "clean_map50": round(mc["map50"], 2),
        "clean_precision": round(mc["precision"], 2),
        "clean_recall": round(mc["recall"], 2),
        "static_adv_map50": round(ms["map50"], 2),
        "static_asr": round(s_asr, 2),
        "adaptive_adv_map50": round(ma["map50"], 2),
        "adaptive_asr": round(a_asr, 2),
        "disagree_clean": dc,
        "disagree_static": ds,
        "disagree_adaptive": da,
        "disagree_auroc": auroc_s,
        "disagree_auroc_adaptive": auroc_a,
        "white_bleed_pct": round(bleed_pct, 3),
        "fps": round(fps, 2),
    }
    print(
        f"  [EVAL] {short:20s} | Clean={row['clean_map50']:5.2f}% (P={row['clean_precision']:5.1f}) | "
        f"Stat={row['static_adv_map50']:5.2f}% (ASR={row['static_asr']:5.2f}%) | "
        f"Adap={row['adaptive_adv_map50']:5.2f}% (ASR={row['adaptive_asr']:5.2f}%) | "
        f"AUROC={str(row['disagree_auroc']):5s} | Bleed={row['white_bleed_pct']:.2f}% | FPS={row['fps']:5.2f}",
        flush=True,
    )
    return row


def save_rows(csv_path: Path, rows: List[Dict]):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rb.set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yaml_path = "data/processed/detection_yolo_full/opixray_full.yaml"
    ckpt_dir = PROJECT_DIR / "artifacts/checkpoints/detection"
    out_dir = PROJECT_DIR / "artifacts/presentation_kit"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "defense_all_11_synced.csv"

    samples = rb.select_stratified(rb.load_test_samples(yaml_path), 50, seed=42)
    imgs_cpu = [rb.load_image_tensor(Path(s["path"]), 640) for s in samples]
    bag_raw = extract_baggage_region(torch.stack(imgs_cpu), white_thresh=0.95, erode_px=8)["raw_mask"]
    print(f">>> Đồng bộ 12 cấu hình (Baseline + 11 phòng thủ) trên {len(samples)} ảnh với ràng buộc 0% tràn nền trắng", flush=True)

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

    rows: List[Dict] = []

    def run_attack(target_adapter, batch_size: int, tag: str) -> Tuple[List[torch.Tensor], float]:
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        adv, areas = rb.generate_adv_dataset(
            adapter=target_adapter,
            imgs_cpu=imgs_cpu,
            samples=samples,
            shape_type="bezier_wire",
            material_name="iron_heavy_metal",
            device=device,
            batch_size=batch_size,
            steps=25,
            eot_samples=2,
            num_restarts=1,
            max_area=0.012,
        )
        bleed = measure_white_bleed(imgs_cpu, adv, bag_raw)
        print(f"\n>>> [ATTACK {tag}] {time.perf_counter()-t0:.1f}s | area={np.mean(areas):.2f}% | white_bleed={bleed:.3f}%", flush=True)
        return adv, bleed

    # Nhóm 1: Baseline YOLOv8s (đồng thời tạo tập Static Transfer dùng chung)
    static_adv, bleed_base = run_attack(ad_v8, batch_size=4, tag="1/7 Baseline YOLOv8s")
    rows.append(evaluate_entry(
        "Baseline", "Baseline: YOLOv8s", "Baseline: YOLOv8s (Spatial Only)",
        ad_v8, imgs_cpu, static_adv, static_adv, samples, device, bleed_base, is_baseline=True,
    ))
    save_rows(csv_path, rows)

    # Nhóm 2: Phase 1 — A1: WBF (V8+RT, 1.0/1.0)
    ad_a1 = DefenseEnsembleAdapter([ad_v8, ad_rt], weights=[1.0, 1.0], label_offsets=[0, 0], mode="wbf", iou_thr=0.55, skip_box_thr=0.05)
    adv_a1, bleed_a1 = run_attack(ad_a1, batch_size=2, tag="2/7 Phase 1: V8+RT (1.0/1.0)")
    rows.append(evaluate_entry(
        "Phase 1", "A1: WBF (V8+RT)", "Defense A1: WBF (YOLOv8s + RT-DETR-L)",
        ad_a1, imgs_cpu, static_adv, adv_a1, samples, device, bleed_a1,
    ))
    save_rows(csv_path, rows)

    # Nhóm 3: Phase 1 — A2 & B (V8+FR+RT, 1.0/1.0/1.0)
    if (ckpt_dir / "fasterrcnn_opixray_best.pth").exists():
        ad_fr = rb.load_adapter("FasterRCNN", ckpt_dir, device)
        off_fr = rb.calibrate_label_offset(run_inference_with_meta(ad_fr, imgs_cpu[:10], device, batch_size=4), samples[:10])
        ad_a2 = DefenseEnsembleAdapter([ad_v8, ad_fr, ad_rt], weights=[1.0, 1.0, 1.0], label_offsets=[0, off_fr, 0], mode="wbf", iou_thr=0.55, skip_box_thr=0.05)
        ad_b = DefenseEnsembleAdapter([ad_v8, ad_fr, ad_rt], weights=[1.0, 1.0, 1.0], label_offsets=[0, off_fr, 0], mode="or", iou_thr=0.55, skip_box_thr=0.05)
        adv_3a, bleed_3a = run_attack(ad_a2, batch_size=2, tag="3/7 Phase 1: 3-Arch (V8+FR+RT)")
        rows.append(evaluate_entry(
            "Phase 1", "A2: WBF (3-Arch)", "Defense A2: WBF (YOLOv8s + FasterRCNN + RT-DETR-L)",
            ad_a2, imgs_cpu, static_adv, adv_3a, samples, device, bleed_3a,
        ))
        rows.append(evaluate_entry(
            "Phase 1", "B: OR (3-Arch)", "Defense B: OR-rule (YOLOv8s + FasterRCNN + RT-DETR-L)",
            ad_b, imgs_cpu, static_adv, adv_3a, samples, device, bleed_3a,
        ))
        save_rows(csv_path, rows)
        del ad_fr, ad_a2, ad_b
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Nhóm 4: Phase 2 — C1 & C2 (Multi-View Spatial+Wav+Log, 1.0/1.0/1.0)
    ad_c1 = DefenseEnsembleAdapter([ad_v8, ad_wav, ad_log], weights=[1.0, 1.0, 1.0], label_offsets=[0, 0, 0], mode="wbf", iou_thr=0.55, skip_box_thr=0.05)
    ad_c2 = DefenseEnsembleAdapter([ad_v8, ad_wav, ad_log], weights=[1.0, 1.0, 1.0], label_offsets=[0, 0, 0], mode="or", iou_thr=0.55, skip_box_thr=0.05)
    adv_mv1, bleed_mv1 = run_attack(ad_c1, batch_size=4, tag="4/7 Phase 2: Multi-View (1.0/1.0/1.0)")
    rows.append(evaluate_entry(
        "Phase 2", "C1: MV-WBF", "Defense C1: Multi-View WBF (Spatial+Wavelet+Log)",
        ad_c1, imgs_cpu, static_adv, adv_mv1, samples, device, bleed_mv1,
    ))
    rows.append(evaluate_entry(
        "Phase 2", "C2: MV-OR", "Defense C2: Multi-View OR (Spatial+Wavelet+Log)",
        ad_c2, imgs_cpu, static_adv, adv_mv1, samples, device, bleed_mv1,
    ))
    save_rows(csv_path, rows)

    # Nhóm 5: Phase 3 — T1a & T1b (V8+RT, w=1.0/1.5)
    ad_t1a = CalibratedDefenseEnsembleAdapter([ad_v8, ad_rt], weights=[1.0, 1.5], label_offsets=[0, 0], score_scales=None, mode="wbf", iou_thr=0.55, skip_box_thr=0.05)
    ad_t1b = CalibratedDefenseEnsembleAdapter([ad_v8, ad_rt], weights=[1.0, 1.5], label_offsets=[0, 0], score_scales=[0.95, 1.0], mode="or", iou_thr=0.55, skip_box_thr=0.05)
    adv_t1, bleed_t1 = run_attack(ad_t1a, batch_size=2, tag="5/7 Phase 3: V8+RT Tuned (1.0/1.5)")
    rows.append(evaluate_entry(
        "Phase 3", "T1a: W-WBF (V8+RT)", "T1a: Weighted-WBF (V8+RT, w=1.0/1.5)",
        ad_t1a, imgs_cpu, static_adv, adv_t1, samples, device, bleed_t1,
    ))
    rows.append(evaluate_entry(
        "Phase 3", "T1b: Cal-OR (V8+RT)", "T1b: Calibrated OR (V8+RT, s=0.95/1.0)",
        ad_t1b, imgs_cpu, static_adv, adv_t1, samples, device, bleed_t1,
    ))
    save_rows(csv_path, rows)

    # Nhóm 6: Phase 3 — T2a & T2b (MV, w=1.5/1.0/0.6)
    ad_t2a = CalibratedDefenseEnsembleAdapter([ad_v8, ad_wav, ad_log], weights=[1.5, 1.0, 0.6], label_offsets=[0, 0, 0], score_scales=None, mode="wbf", iou_thr=0.55, skip_box_thr=0.05)
    ad_t2b = CalibratedDefenseEnsembleAdapter([ad_v8, ad_wav, ad_log], weights=[1.5, 1.0, 0.6], label_offsets=[0, 0, 0], score_scales=[1.0, 0.80, 0.65], mode="or", iou_thr=0.55, skip_box_thr=0.05)
    adv_t2, bleed_t2 = run_attack(ad_t2a, batch_size=4, tag="6/7 Phase 3: Multi-View Tuned (1.5/1.0/0.6)")
    rows.append(evaluate_entry(
        "Phase 3", "T2a: MV W-WBF", "T2a: Weighted-WBF Multi-View (1.5/1.0/0.6)",
        ad_t2a, imgs_cpu, static_adv, adv_t2, samples, device, bleed_t2,
    ))
    rows.append(evaluate_entry(
        "Phase 3", "T2b: MV Cal-OR", "T2b: Calibrated OR Multi-View (1.0/0.80/0.65)",
        ad_t2b, imgs_cpu, static_adv, adv_t2, samples, device, bleed_t2,
    ))
    save_rows(csv_path, rows)

    # Nhóm 7: Phase 3 — T3a & T3b (Hybrid V8+Wav+RT, w=1.0/0.7/1.5)
    ad_t3a = CalibratedDefenseEnsembleAdapter([ad_v8, ad_wav, ad_rt], weights=[1.0, 0.7, 1.5], label_offsets=[0, 0, 0], score_scales=None, mode="wbf", iou_thr=0.55, skip_box_thr=0.05)
    ad_t3b = CalibratedDefenseEnsembleAdapter([ad_v8, ad_wav, ad_rt], weights=[1.0, 0.7, 1.5], label_offsets=[0, 0, 0], score_scales=[0.95, 0.80, 1.0], mode="or", iou_thr=0.55, skip_box_thr=0.05)
    adv_t3, bleed_t3 = run_attack(ad_t3a, batch_size=2, tag="7/7 Phase 3: Hybrid (V8+Wav+RT)")
    rows.append(evaluate_entry(
        "Phase 3", "T3a: Hybrid W-WBF", "T3a: Hybrid Weighted-WBF (V8+Wav+RT, 1.0/0.7/1.5)",
        ad_t3a, imgs_cpu, static_adv, adv_t3, samples, device, bleed_t3,
    ))
    rows.append(evaluate_entry(
        "Phase 3", "T3b: Hybrid Cal-OR", "T3b: Hybrid Calibrated OR (V8+Wav+RT, 0.95/0.80/1.0)",
        ad_t3b, imgs_cpu, static_adv, adv_t3, samples, device, bleed_t3,
    ))
    save_rows(csv_path, rows)
    print(f"\n>>> HOÀN TẤT ĐỒNG BỘ 12 CẤU HÌNH! Đã lưu tại: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
