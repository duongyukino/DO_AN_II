import csv
import gc
import os
import sys
import time
from pathlib import Path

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
from phys_adv.baggage_mask import extract_baggage_region
from phys_adv.defense.transforms import HaarWaveletTransform
from phys_adv.defense.ensemble import TransformedDetectorAdapter
from phys_adv.defense.pres_utils import CalibratedDefenseEnsembleAdapter, run_inference_with_meta


def main():
    rb.set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yaml_path = "data/processed/detection_yolo_full/opixray_full.yaml"
    ckpt_dir = PROJECT_DIR / "artifacts/checkpoints/detection"
    out_dir = PROJECT_DIR / "artifacts/presentation_kit"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "eval_stress_test_adaptive.csv"

    num_images = 30
    all_samples = rb.load_test_samples(yaml_path)
    assert len(all_samples) > 0, f"Không nạp được ảnh test từ {yaml_path}"
    samples = rb.select_stratified(all_samples, num_images, seed=42)
    imgs_cpu = [rb.load_image_tensor(Path(s["path"]), 640) for s in samples]
    bag_raw = extract_baggage_region(torch.stack(imgs_cpu), white_thresh=0.95, erode_px=8)["raw_mask"]
    print(f">>> Stress Test Adaptive EOT-PGD (0% tràn nền trắng) trên {len(samples)} ảnh...", flush=True)

    ad_v8 = rb.load_adapter("YOLOv8s", ckpt_dir, device)
    ad_rt = rb.load_adapter("RT-DETR-L", ckpt_dir, device)
    ad_wav = TransformedDetectorAdapter(
        YOLODetectorAdapter(YOLO(str(ckpt_dir / "yolov8s_wavelet_best.pt")).model.to(device), yolo_format="yolov8"),
        HaarWaveletTransform(mode="denoise", threshold=0.05).to(device),
    )

    ad_t1b = CalibratedDefenseEnsembleAdapter(
        [ad_v8, ad_rt], weights=[1.0, 1.5], label_offsets=[0, 0],
        score_scales=[0.95, 1.0], mode="or", iou_thr=0.55, skip_box_thr=0.05,
    )
    ad_t3b = CalibratedDefenseEnsembleAdapter(
        [ad_v8, ad_wav, ad_rt], weights=[1.0, 0.7, 1.5], label_offsets=[0, 0, 0],
        score_scales=[0.95, 0.80, 1.0], mode="or", iou_thr=0.55, skip_box_thr=0.05,
    )

    models = [
        ("Baseline: YOLOv8s", ad_v8, 4),
        ("T1b: Cal-OR (V8+RT)", ad_t1b, 2),
        ("T3b: Hybrid Cal-OR", ad_t3b, 2),
    ]
    scenarios = [
        ("Wire-Std (25s x 1r)", "bezier_wire", "iron_heavy_metal", 25, 2, 1, 0.012),
        ("Wire-Strong (50s x 2r)", "bezier_wire", "iron_heavy_metal", 50, 2, 2, 0.012),
        ("Stick-CrossShape (25s x 1r)", "stick", "iron_heavy_metal", 25, 2, 1, 0.012),
    ]

    clean_metrics = {}
    for m_name, adapter, _ in models:
        c_preds = run_inference_with_meta(adapter, imgs_cpu, device, batch_size=4)
        clean_metrics[m_name] = rb.evaluate_metrics(c_preds, samples, label_offset=0, conf_thresh=0.25)
        print(f"[CLEAN {len(samples)} ảnh] {m_name:22s} | mAP@50={clean_metrics[m_name]['map50']:.2f}%", flush=True)

    rows = []
    for sc_name, shape, mat, steps, eot, restarts, max_area in scenarios:
        print(f"\n=== Kịch bản: {sc_name} ({shape} / {mat}) ===", flush=True)
        for m_name, adapter, bs in models:
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            adv_imgs, areas = rb.generate_adv_dataset(
                adapter=adapter,
                imgs_cpu=imgs_cpu,
                samples=samples,
                shape_type=shape,
                material_name=mat,
                device=device,
                batch_size=bs,
                steps=steps,
                eot_samples=eot,
                num_restarts=restarts,
                max_area=max_area,
            )
            bleeds = []
            for i in range(len(imgs_cpu)):
                dm = (imgs_cpu[i] - adv_imgs[i]).abs().mean(dim=0) > 0.01
                om = (bag_raw[i] < 0.5)
                bleeds.append(100.0 * float((dm & om).sum().item()) / max(int(dm.sum().item()), 1))

            a_preds = run_inference_with_meta(adapter, adv_imgs, device, batch_size=4)
            m_adv = rb.evaluate_metrics(a_preds, samples, label_offset=0, conf_thresh=0.25)
            asr = rb.compute_asr(clean_metrics[m_name]["gt_detected_flags"], m_adv["gt_detected_flags"])

            row = {
                "scenario": sc_name,
                "shape": shape,
                "steps": steps,
                "restarts": restarts,
                "method": m_name,
                "clean_map50": round(clean_metrics[m_name]["map50"], 2),
                "adaptive_map50": round(m_adv["map50"], 2),
                "adaptive_asr": round(asr, 2),
                "mean_area_pct": round(float(np.mean(areas)), 2),
                "white_bleed_pct": round(float(np.mean(bleeds)), 3),
            }
            rows.append(row)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

            print(
                f"  [{time.perf_counter()-t0:5.1f}s] {m_name:22s} | Adapt mAP@50={row['adaptive_map50']:5.2f}% | "
                f"Adapt ASR={row['adaptive_asr']:5.2f}% | area={row['mean_area_pct']:.2f}% | bleed={row['white_bleed_pct']:.2f}%",
                flush=True,
            )

    sc_labels = [s[0] for s in scenarios]
    m_labels = [m[0] for m in models]
    colors = ["#5C6B73", "#DC2626", "#7C3AED"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7), dpi=300)
    fig.patch.set_facecolor("white")
    x = np.arange(len(sc_labels))
    w = 0.25
    max_asr = max(float(r["adaptive_asr"]) for r in rows)
    min_map = min(float(r["adaptive_map50"]) for r in rows)
    asr_ylim = (0, max(20.0, max_asr + 5.0))
    map_ylim = (max(0.0, min(55.0, min_map - 10.0)), 106.0)

    for p_idx, (metric_key, ylabel, title, ylim) in enumerate([
        ("adaptive_asr", "Adaptive ASR (%, lower is better)", "(a) Adaptive ASR Under Stress & Cross-Shape", asr_ylim),
        ("adaptive_map50", "Adaptive mAP@50 (%, higher is better)", "(b) Adaptive mAP@50 Under Stress & Cross-Shape", map_ylim),
    ]):
        ax = axes[p_idx]
        for j, m_name in enumerate(m_labels):
            vals = [next(r[metric_key] for r in rows if r["scenario"] == sc and r["method"] == m_name) for sc in sc_labels]
            bars = ax.bar(x + (j - 1) * w, vals, width=w, label=m_name, color=colors[j])
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}",
                        ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(sc_labels, fontsize=9.0)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, loc="upper left" if p_idx == 0 else "lower left", fontsize=8.8)

    plt.tight_layout(pad=1.5)
    fig.savefig(out_dir / "fig3b_stress_test_robustness.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("    [SAVED] fig3b_stress_test_robustness.png", flush=True)


if __name__ == "__main__":
    main()
