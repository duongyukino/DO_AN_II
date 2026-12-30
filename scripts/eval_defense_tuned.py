import argparse
import csv
import gc
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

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
from phys_adv.defense.fusion import weighted_boxes_fusion
from phys_adv.defense.transforms import HaarWaveletTransform, LogAttenuationTransform
from phys_adv.defense.ensemble import TransformedDetectorAdapter, DefenseEnsembleAdapter


class CalibratedDefenseEnsembleAdapter(DefenseEnsembleAdapter):
    """
    Mở rộng DefenseEnsembleAdapter với hệ số hiệu chỉnh độ tự tin theo từng nhánh (`score_scales`)
    cho chế độ Calibrated OR-rule: s_cal = alpha_m * s_raw (với alpha_m dựa trên năng lực sạch).
    """
    def __init__(
        self,
        adapters,
        weights=None,
        label_offsets=None,
        score_scales: Optional[Sequence[float]] = None,
        mode: str = "wbf",
        iou_thr: float = 0.55,
        skip_box_thr: float = 0.05,
        conf_thresh: float = 0.25,
    ) -> None:
        super().__init__(
            adapters=adapters,
            weights=weights,
            label_offsets=label_offsets,
            mode=mode,
            iou_thr=iou_thr,
            skip_box_thr=skip_box_thr,
            conf_thresh=conf_thresh,
        )
        self.score_scales = (
            [float(s) for s in score_scales]
            if score_scales is not None
            else [1.0] * len(self.adapters)
        )

    @torch.no_grad()
    def predict_detections(
        self,
        images: torch.Tensor,
        conf_thresh: Optional[float] = None,
        iou_thresh: float = 0.45,
        max_det: int = 100,
    ) -> List[Dict[str, torch.Tensor]]:
        device = images.device
        batch_size = images.shape[0]
        sub_thr = self.skip_box_thr if conf_thresh is None else min(self.skip_box_thr, float(conf_thresh))

        all_preds = [
            ad.predict_detections(images, conf_thresh=sub_thr, iou_thresh=iou_thresh, max_det=max_det)
            for ad in self.adapters
        ]

        fused_outputs: List[Dict[str, torch.Tensor]] = []
        for b in range(batch_size):
            boxes_list, scores_list, labels_list = [], [], []
            for m_idx, preds_m in enumerate(all_preds):
                p = preds_m[b]
                boxes = p["boxes"].detach().cpu().numpy().astype(np.float32).reshape(-1, 4)
                scores = p["scores"].detach().cpu().numpy().astype(np.float32).reshape(-1)
                labels = p["labels"].detach().cpu().numpy().astype(np.int64).reshape(-1)
                labels = labels + int(self.label_offsets[m_idx])

                valid = labels >= 0
                cal_scores = np.clip(scores[valid] * self.score_scales[m_idx], 0.0, 1.0)
                boxes_list.append(boxes[valid])
                scores_list.append(cal_scores)
                labels_list.append(labels[valid])

            f_boxes, f_scores, f_labels, f_disagree = weighted_boxes_fusion(
                boxes_list=boxes_list,
                scores_list=scores_list,
                labels_list=labels_list,
                weights=self.weights,
                iou_thr=self.iou_thr,
                skip_box_thr=sub_thr,
                mode=self.mode,
            )

            if conf_thresh is not None and len(f_scores) > 0:
                keep = f_scores >= float(conf_thresh)
                f_boxes, f_scores, f_labels, f_disagree = (
                    f_boxes[keep], f_scores[keep], f_labels[keep], f_disagree[keep]
                )

            fused_outputs.append({
                "boxes": torch.from_numpy(f_boxes[:max_det]).to(device=device, dtype=torch.float32),
                "scores": torch.from_numpy(f_scores[:max_det]).to(device=device, dtype=torch.float32),
                "labels": torch.from_numpy(f_labels[:max_det]).to(device=device, dtype=torch.long),
                "disagreement": torch.from_numpy(f_disagree[:max_det]).to(device=device, dtype=torch.float32),
            })
        return fused_outputs


@torch.no_grad()
def run_inference_with_meta(adapter, imgs_cpu: List[torch.Tensor], device: torch.device, batch_size: int = 4):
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
    print(f">>> Đã nạp {len(imgs_cpu)} ảnh kiểm thử phân tầng (seed={args.seed}).", flush=True)

    # 1. Nạp 4 mô hình thành phần (không dùng Faster R-CNN để loại nút thắt tốc độ & Precision)
    ad_v8 = rb.load_adapter("YOLOv8s", ckpt_dir, device)
    ad_rt = rb.load_adapter("RT-DETR-L", ckpt_dir, device)
    ad_wav_raw = YOLODetectorAdapter(
        YOLO(str(ckpt_dir / "yolov8s_wavelet_best.pt")).model.to(device), yolo_format="yolov8"
    )
    ad_log_raw = YOLODetectorAdapter(
        YOLO(str(ckpt_dir / "yolov8s_log_best.pt")).model.to(device), yolo_format="yolov8"
    )
    ad_wav = TransformedDetectorAdapter(ad_wav_raw, HaarWaveletTransform(mode="denoise", threshold=0.05).to(device))
    ad_log = TransformedDetectorAdapter(ad_log_raw, LogAttenuationTransform(eps=1e-3).to(device))

    # Kiểm chứng nhanh bản vá RT-DETR-L trước khi chạy dài
    rt_chk_preds = run_inference_with_meta(ad_rt, imgs_cpu[:10], device, batch_size=4)
    off_rt = rb.calibrate_label_offset(rt_chk_preds, samples[:10])
    m_rt_chk = rb.evaluate_metrics(rt_chk_preds, samples[:10], label_offset=off_rt, conf_thresh=0.25)
    print(f">>> Kiểm chứng RT-DETR-L (10 ảnh đầu): offset={off_rt}, mAP@50={m_rt_chk['map50']:.2f}%", flush=True)
    assert off_rt == 0 and m_rt_chk["map50"] > 75.0, (
        "RT-DETR-L bất thường — hãy kiểm tra xem phys_adv/detectors.py đã giữ bản vá Ultralytics 8.4 chưa!"
    )

    # 2. Sinh 1 bộ tấn công TĨNH trên YOLOv8s Spatial (giống hệt Giai đoạn 1 & 2)
    print(f"\n>>> [1/3] Sinh mẫu tấn công TĨNH trên YOLOv8s Spatial ({args.shape} / {args.material})...", flush=True)
    t_s = time.perf_counter()
    static_adv_imgs, _ = rb.generate_adv_dataset(
        adapter=ad_v8,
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
    print(f"    Xong tấn công tĩnh ({time.perf_counter()-t_s:.1f}s).", flush=True)

    # 3. 6 cấu hình tinh chỉnh chia theo 3 khóa Adaptive (mỗi cặp dùng chung attack_loss)
    configs = [
        ("Baseline: YOLOv8s (Spatial Only)", ad_v8, None),
        (
            "T1a: Weighted-WBF (V8+RT, w=1.0/1.5)",
            CalibratedDefenseEnsembleAdapter(
                [ad_v8, ad_rt], weights=[1.0, 1.5], label_offsets=[0, 0],
                score_scales=None, mode="wbf", iou_thr=0.55, skip_box_thr=0.05
            ),
            "grp_v8_rt",
        ),
        (
            "T1b: Calibrated OR (V8+RT, s=0.95/1.0)",
            CalibratedDefenseEnsembleAdapter(
                [ad_v8, ad_rt], weights=[1.0, 1.5], label_offsets=[0, 0],
                score_scales=[0.95, 1.0], mode="or", iou_thr=0.55, skip_box_thr=0.05
            ),
            "grp_v8_rt",
        ),
        (
            "T2a: Weighted-WBF Multi-View (1.5/1.0/0.6)",
            CalibratedDefenseEnsembleAdapter(
                [ad_v8, ad_wav, ad_log], weights=[1.5, 1.0, 0.6], label_offsets=[0, 0, 0],
                score_scales=None, mode="wbf", iou_thr=0.55, skip_box_thr=0.05
            ),
            "grp_mv_w",
        ),
        (
            "T2b: Calibrated OR Multi-View (1.0/0.80/0.65)",
            CalibratedDefenseEnsembleAdapter(
                [ad_v8, ad_wav, ad_log], weights=[1.5, 1.0, 0.6], label_offsets=[0, 0, 0],
                score_scales=[1.0, 0.80, 0.65], mode="or", iou_thr=0.55, skip_box_thr=0.05
            ),
            "grp_mv_w",
        ),
        (
            "T3a: Hybrid Weighted-WBF (V8+Wav+RT, 1.0/0.7/1.5)",
            CalibratedDefenseEnsembleAdapter(
                [ad_v8, ad_wav, ad_rt], weights=[1.0, 0.7, 1.5], label_offsets=[0, 0, 0],
                score_scales=None, mode="wbf", iou_thr=0.55, skip_box_thr=0.05
            ),
            "grp_hybrid",
        ),
        (
            "T3b: Hybrid Calibrated OR (V8+Wav+RT, 0.95/0.80/1.0)",
            CalibratedDefenseEnsembleAdapter(
                [ad_v8, ad_wav, ad_rt], weights=[1.0, 0.7, 1.5], label_offsets=[0, 0, 0],
                score_scales=[0.95, 0.80, 1.0], mode="or", iou_thr=0.55, skip_box_thr=0.05
            ),
            "grp_hybrid",
        ),
    ]

    print("\n>>> [2/3] Bắt đầu đánh giá 6 cấu hình tinh chỉnh & lai ghép...", flush=True)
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
                print(f"    -> Chạy Adaptive EOT-PGD cho nhóm '{adapt_key}' (batch={args.adaptive_batch})...", flush=True)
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
                    f"    -> Xong Adaptive '{adapt_key}' ({time.perf_counter()-t_ad:.1f}s) | area={np.mean(adapt_areas):.2f}%",
                    flush=True,
                )
            else:
                print(f"    -> Tái sử dụng mẫu Adaptive của nhóm '{adapt_key}'.", flush=True)

            adapt_adv_imgs, _ = adaptive_cache[adapt_key]
            adapt_preds = run_inference_with_meta(adapter, adapt_adv_imgs, device, batch_size=4)
            m_adapt = rb.evaluate_metrics(adapt_preds, samples, label_offset=0, conf_thresh=0.25)
            adaptive_asr = rb.compute_asr(m_clean["gt_detected_flags"], m_adapt["gt_detected_flags"])
            adaptive_map50 = m_adapt["map50"]
            dis_adapt = float(per_image_disagreement(adapt_preds).mean())
        else:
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
            f"Static mAP={row['static_adv_map50']:5.2f}% (ASR={row['static_asr']:5.2f}%) | "
            f"Adapt mAP={str(row['adaptive_adv_map50']):>5}% (ASR={str(row['adaptive_asr']):>5}%) | "
            f"AUROC={row['disagree_auroc']} | FPS={row['fps']:.1f}",
            flush=True,
        )

    csv_path = out_dir / "defense_phase3_tuned.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n>>> [3/3] Đã lưu bảng kết quả tinh chỉnh tại: {csv_path}\n", flush=True)
    print(csv_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
