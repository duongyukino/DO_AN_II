import argparse
import csv
import gc
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

import run_benchmark as rb
from phys_adv.defense.ensemble import DefenseEnsembleAdapter


def get_sample_path(sample: Dict) -> Path:
    for k in ("img_path", "image_path", "path", "file", "img"):
        if k in sample:
            return Path(sample[k])
    raise KeyError(f"Không tìm thấy khóa đường dẫn ảnh trong sample: {list(sample.keys())}")


def load_adapter_safe(name_candidates: List[str], ckpt_dir: Path, device: torch.device):
    last_err = None
    for name in name_candidates:
        try:
            return rb.load_adapter(name, ckpt_dir, device)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Không thể nạp adapter với các tên {name_candidates}: {last_err}")


@torch.no_grad()
def run_inference_with_meta(adapter, imgs_cpu: List[torch.Tensor], device: torch.device, batch_size: int = 8):
    """Giống rb.run_inference nhưng giữ nguyên khóa 'disagreement' của Ensemble."""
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
    fps = len(imgs_cpu) / max(dt, 1e-9)
    return preds, fps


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
    parser = argparse.ArgumentParser(description="Đánh giá phòng thủ Ensemble (Clean, Static ASR, Adaptive ASR, FPS)")
    parser.add_argument("--data", type=str, default="data/processed/detection_yolo_full/opixray_full.yaml")
    parser.add_argument("--ckpt-dir", type=str, default="artifacts/checkpoints/detection")
    parser.add_argument("--out-dir", type=str, default="artifacts/defense_results")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--num-images", type=int, default=50)
    parser.add_argument("--shape", type=str, default="bezier_wire")
    parser.add_argument("--material", type=str, default="iron_heavy_metal")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--eot-samples", type=int, default=2)
    parser.add_argument("--num-restarts", type=int, default=1)
    parser.add_argument("--max-area", type=float, default=0.012)
    parser.add_argument("--static-batch", type=int, default=4)
    parser.add_argument("--adaptive-batch", type=int, default=2)
    parser.add_argument("--skip-adaptive", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rb.set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f">>> Thiết bị: {device} | Dữ liệu: {args.data} | Số ảnh đánh giá: {args.num_images}", flush=True)
    all_samples = rb.load_test_samples(args.data)
    samples = rb.select_stratified(all_samples, args.num_images, seed=args.seed)
    imgs_cpu = [rb.load_image_tensor(get_sample_path(s), args.img_size) for s in samples]
    print(f">>> Đã nạp {len(imgs_cpu)} ảnh kiểm thử phân tầng ({args.img_size}x{args.img_size}).", flush=True)

    print(">>> [1/4] Đang nạp 3 họ kiến trúc & hiệu chỉnh label_offset...", flush=True)
    ad_v8 = load_adapter_safe(["YOLOv8s"], ckpt_dir, device)
    ad_frcnn = load_adapter_safe(["FasterRCNN", "Faster R-CNN"], ckpt_dir, device)
    ad_rtdetr = load_adapter_safe(["RT-DETR-L", "RTDETR-L"], ckpt_dir, device)

    off_v8 = rb.calibrate_label_offset(run_inference_with_meta(ad_v8, imgs_cpu[:10], device, batch_size=4), samples[:10])
    off_frcnn = rb.calibrate_label_offset(run_inference_with_meta(ad_frcnn, imgs_cpu[:10], device, batch_size=4), samples[:10])
    off_rtdetr = rb.calibrate_label_offset(run_inference_with_meta(ad_rtdetr, imgs_cpu[:10], device, batch_size=4), samples[:10])
    print(f"    label_offset -> YOLOv8s: {off_v8} | Faster R-CNN: {off_frcnn} | RT-DETR-L: {off_rtdetr}", flush=True)

    print(f"\n>>> [2/4] Sinh mẫu tấn công TĨNH trên YOLOv8s ({args.shape} / {args.material}, steps={args.steps})...", flush=True)
    t_atk = time.perf_counter()
    static_adv_imgs, static_areas = rb.generate_adv_dataset(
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
    print(
        f"    Hoàn tất tấn công tĩnh sau {time.perf_counter()-t_atk:.1f}s | "
        f"diện tích vật cản TB = {np.mean(static_areas):.2f}%",
        flush=True,
    )

    # Mỗi phần tử: (tên, adapter, label_offset, adaptive_cache_key hoặc None)
    # Lưu ý: A2 (WBF 3 mô hình) và B (OR-rule 3 mô hình) có chung attack_loss -> tái sử dụng mẫu Adaptive
    defenses = [
        ("Baseline: YOLOv8s (No Defense)", ad_v8, off_v8, None),
        ("Single: Faster R-CNN", ad_frcnn, off_frcnn, None),
        ("Single: RT-DETR-L", ad_rtdetr, off_rtdetr, None),
        (
            "Defense A1: WBF (YOLOv8s + RT-DETR)",
            DefenseEnsembleAdapter(
                [ad_v8, ad_rtdetr], weights=[1.0, 1.0],
                label_offsets=[off_v8, off_rtdetr], mode="wbf", iou_thr=0.55, skip_box_thr=0.05
            ),
            0, "ens_v8_rt",
        ),
        (
            "Defense A2: WBF (YOLOv8s + FRCNN + RT-DETR)",
            DefenseEnsembleAdapter(
                [ad_v8, ad_frcnn, ad_rtdetr], weights=[1.0, 1.0, 1.0],
                label_offsets=[off_v8, off_frcnn, off_rtdetr], mode="wbf", iou_thr=0.55, skip_box_thr=0.05
            ),
            0, "ens_all3",
        ),
        (
            "Defense B: OR-rule (YOLOv8s + FRCNN + RT-DETR)",
            DefenseEnsembleAdapter(
                [ad_v8, ad_frcnn, ad_rtdetr], weights=[1.0, 1.0, 1.0],
                label_offsets=[off_v8, off_frcnn, off_rtdetr], mode="or", iou_thr=0.55, skip_box_thr=0.05
            ),
            0, "ens_all3",
        ),
    ]

    print("\n>>> [3/4] Bắt đầu đo Clean mAP@50, Static ASR, Adaptive ASR, Disagreement và FPS...", flush=True)
    adaptive_cache = {}
    rows = []

    for name, model_adapter, lbl_off, adapt_key in defenses:
        print(f"\n--- Đang đánh giá: {name} ---", flush=True)
        clean_preds, fps = measure_inference_and_fps(model_adapter, imgs_cpu, device, batch_size=4)
        m_clean = rb.evaluate_metrics(clean_preds, samples, label_offset=lbl_off, conf_thresh=0.25)

        static_preds = run_inference_with_meta(model_adapter, static_adv_imgs, device, batch_size=4)
        m_static = rb.evaluate_metrics(static_preds, samples, label_offset=lbl_off, conf_thresh=0.25)
        static_asr = rb.compute_asr(m_clean["gt_detected_flags"], m_static["gt_detected_flags"])

        d_clean_arr = per_image_disagreement(clean_preds)
        d_static_arr = per_image_disagreement(static_preds)
        dis_clean = float(d_clean_arr.mean())
        dis_static = float(d_static_arr.mean())
        dis_auroc = compute_auroc(d_clean_arr, d_static_arr) if adapt_key is not None else np.nan

        adaptive_asr = np.nan
        adaptive_map50 = np.nan
        dis_adapt = np.nan

        if adapt_key is not None and not args.skip_adaptive:
            if adapt_key not in adaptive_cache:
                print(f"    -> Chạy Adaptive EOT-PGD cho nhóm '{adapt_key}' (batch={args.adaptive_batch})...", flush=True)
                t_ad = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
                adapt_adv_imgs, adapt_areas = rb.generate_adv_dataset(
                    adapter=model_adapter,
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
                    f"    -> Xong sinh mẫu Adaptive '{adapt_key}' ({time.perf_counter()-t_ad:.1f}s) | "
                    f"diện tích TB={np.mean(adapt_areas):.2f}%",
                    flush=True,
                )
            else:
                print(f"    -> Tái sử dụng mẫu Adaptive của nhóm '{adapt_key}' (cùng attack_loss).", flush=True)

            adapt_adv_imgs, _ = adaptive_cache[adapt_key]
            adapt_preds = run_inference_with_meta(model_adapter, adapt_adv_imgs, device, batch_size=4)
            m_adapt = rb.evaluate_metrics(adapt_preds, samples, label_offset=lbl_off, conf_thresh=0.25)
            adaptive_asr = rb.compute_asr(m_clean["gt_detected_flags"], m_adapt["gt_detected_flags"])
            adaptive_map50 = m_adapt["map50"]
            dis_adapt = float(per_image_disagreement(adapt_preds).mean())
        elif name.startswith("Baseline: YOLOv8s"):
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

    csv_path = out_dir / "defense_phase1_cross_arch.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n>>> [4/4] Đã lưu bảng kết quả phòng thủ tại: {csv_path}\n", flush=True)
    print(csv_path.read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
