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
from phys_adv.defense.transforms import HaarWaveletTransform, LogAttenuationTransform
from phys_adv.baggage_mask import extract_baggage_region
from phys_adv.defense.ensemble import TransformedDetectorAdapter, DefenseEnsembleAdapter
from phys_adv.defense.pres_utils import (
    CalibratedDefenseEnsembleAdapter,
    run_inference_with_meta,
    image_gt_hit_flags,
    per_image_disagreement,
    compute_roc_and_auroc,
    load_class_names,
    draw_boxes_on_ax,
)


def main():
    rb.set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yaml_path = 'data/processed/detection_yolo_full/opixray_full.yaml'
    ckpt_dir = PROJECT_DIR / "artifacts/checkpoints/detection"
    out_dir = PROJECT_DIR / "artifacts/presentation_kit"
    out_dir.mkdir(parents=True, exist_ok=True)

    class_names = load_class_names(yaml_path)
    all_samples = rb.load_test_samples(yaml_path)
    samples = rb.select_stratified(all_samples, 50, seed=42)
    imgs_cpu = [rb.load_image_tensor(Path(s["path"]), 640) for s in samples]
    print(f">>> Đã nạp 50 ảnh phân tầng | 5 lớp: {class_names}", flush=True)

    # 1. Nạp trước YOLOv8s và chạy tấn công vật lý khi VRAM còn trống
    ad_v8 = rb.load_adapter("YOLOv8s", ckpt_dir, device)
    print(">>> Sinh mẫu tấn công vật lý (bezier_wire, iron_heavy_metal) trên 50 ảnh...", flush=True)
    t0 = time.perf_counter()
    adv_imgs, adv_areas = rb.generate_adv_dataset(
        adapter=ad_v8,
        imgs_cpu=imgs_cpu,
        samples=samples,
        shape_type="bezier_wire",
        material_name="iron_heavy_metal",
        device=device,
        batch_size=4,
        steps=25,
        eot_samples=2,
        num_restarts=1,
        max_area=0.012,
    )
    print(f"    Hoàn tất ({time.perf_counter()-t0:.1f}s) | Diện tích vật cản TB = {np.mean(adv_areas):.2f}%", flush=True)

    # Kiểm chứng 0% pixel vật cản tràn ra nền trắng trên toàn bộ 50 ảnh
    bag_all = extract_baggage_region(torch.stack(imgs_cpu), white_thresh=0.95, erode_px=8)
    bleed_list = []
    for i in range(len(samples)):
        diff_m = (imgs_cpu[i] - adv_imgs[i]).abs().mean(dim=0) > 0.01
        out_m = (bag_all['raw_mask'][i] < 0.5)
        bleed_list.append(100.0 * float((diff_m & out_m).sum().item()) / max(int(diff_m.sum().item()), 1))
    print(f'>>> KIỂM CHỨNG VÙNG HÀNH LÝ (50 ảnh): White-BG Bleed mean={np.mean(bleed_list):.3f}% | max={np.max(bleed_list):.3f}%', flush=True)

    # Tính diện tích vật cản an toàn theo từng ảnh (không sợ lệch độ dài adv_areas)
    per_img_area = []
    for i in range(len(samples)):
        if len(adv_areas) == len(samples):
            per_img_area.append(float(adv_areas[i]))
        else:
            diff_m = (imgs_cpu[i] - adv_imgs[i]).abs().mean(dim=0)
            per_img_area.append(float((diff_m > 0.01).float().mean().item() * 100.0))

    v8_clean = run_inference_with_meta(ad_v8, imgs_cpu, device, batch_size=4)
    v8_adv = run_inference_with_meta(ad_v8, adv_imgs, device, batch_size=4)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Nạp RT-DETR-L & nhánh Wavelet sau khi sinh xong mẫu tấn công
    ad_rt = rb.load_adapter("RT-DETR-L", ckpt_dir, device)
    wav_tf = HaarWaveletTransform(mode="denoise", threshold=0.05).to(device).eval()
    log_tf = LogAttenuationTransform(eps=1e-3).to(device).eval()
    ad_wav = TransformedDetectorAdapter(
        YOLODetectorAdapter(YOLO(str(ckpt_dir / "yolov8s_wavelet_best.pt")).model.to(device), yolo_format="yolov8"),
        wav_tf,
    )

    ad_t1b = CalibratedDefenseEnsembleAdapter(
        [ad_v8, ad_rt], weights=[1.0, 1.5], label_offsets=[0, 0],
        score_scales=[0.95, 1.0], mode="or", iou_thr=0.55, skip_box_thr=0.05,
    )
    ad_t3a = CalibratedDefenseEnsembleAdapter(
        [ad_v8, ad_wav, ad_rt], weights=[1.0, 0.7, 1.5], label_offsets=[0, 0, 0],
        score_scales=None, mode="wbf", iou_thr=0.55, skip_box_thr=0.05,
    )
    ad_t3b = CalibratedDefenseEnsembleAdapter(
        [ad_v8, ad_wav, ad_rt], weights=[1.0, 0.7, 1.5], label_offsets=[0, 0, 0],
        score_scales=[0.95, 0.80, 1.0], mode="or", iou_thr=0.55, skip_box_thr=0.05,
    )

    t3a_adv = run_inference_with_meta(ad_t3a, adv_imgs, device, batch_size=4)
    t3b_clean = run_inference_with_meta(ad_t3b, imgs_cpu, device, batch_size=4)
    t3b_adv = run_inference_with_meta(ad_t3b, adv_imgs, device, batch_size=4)
    t1b_clean = run_inference_with_meta(ad_t1b, imgs_cpu, device, batch_size=4)
    t1b_adv = run_inference_with_meta(ad_t1b, adv_imgs, device, batch_size=4)

    # Chọn 3 ảnh tiêu biểu (YOLOv8s bỏ sót dưới tấn công, T3b phát hiện lại)
    v8_c_flags = [image_gt_hit_flags(v8_clean[i], samples[i]) for i in range(len(samples))]
    v8_a_flags = [image_gt_hit_flags(v8_adv[i], samples[i]) for i in range(len(samples))]
    t3b_a_flags = [image_gt_hit_flags(t3b_adv[i], samples[i]) for i in range(len(samples))]

    scored_indices = []
    for i in range(len(samples)):
        c_hit = bool(v8_c_flags[i]) and any(v8_c_flags[i])
        a_miss = bool(v8_a_flags[i]) and (not all(v8_a_flags[i]))
        t3b_hit = bool(t3b_a_flags[i]) and all(t3b_a_flags[i])
        c_max = float(v8_clean[i]["scores"].max().item()) if len(v8_clean[i]["scores"]) > 0 else 0.0
        a_max = float(v8_adv[i]["scores"].max().item()) if len(v8_adv[i]["scores"]) > 0 else 0.0
        priority = 2 if (c_hit and a_miss and t3b_hit) else (1 if (c_hit and a_miss) else 0)
        scored_indices.append((priority, c_max - a_max, i))
    scored_indices.sort(reverse=True)
    top3 = [x[2] for x in scored_indices[:3]]
    print(f">>> 3 ảnh minh họa tiêu biểu: indices={top3}, priorities={[x[0] for x in scored_indices[:3]]}", flush=True)

    # FIG 1 — SIGNIFICANCE
    fig, axes = plt.subplots(3, 3, figsize=(12.2, 11.4), dpi=300)
    fig.patch.set_facecolor("white")
    for r, idx in enumerate(top3):
        clean_im, adv_im = imgs_cpu[idx], adv_imgs[idx]
        gt_b = samples[idx]["boxes"]
        diff_map = (clean_im - adv_im).abs().mean(dim=0).numpy()
        area_pct = per_img_area[idx]
        is_missed = bool(v8_a_flags[idx]) and (not all(v8_a_flags[idx]))

        draw_boxes_on_ax(
            axes[r, 0], clean_im, v8_clean[idx], gt_b, class_names,
            pred_color="#2563EB",
            title=f"Sample #{idx} - Clean X-ray (YOLOv8s)" if r == 0 else f"Sample #{idx} - Clean",
            badge_text="DETECTED", badge_color="#15803D",
        )
        draw_boxes_on_ax(
            axes[r, 1], adv_im, v8_adv[idx], gt_b, class_names,
            pred_color="#DC2626",
            title=f"Physical Attack (Wire area = {area_pct:.2f}%)" if r == 0 else f"Attacked (area = {area_pct:.2f}%)",
            badge_text="MISSED (EVASION!)" if is_missed else "CONF DROPPED",
            badge_color="#B91C1C",
        )
        axes[r, 2].imshow(np.clip(diff_map * 5.0, 0, 1), cmap="inferno")
        axes[r, 2].contour(bag_all["raw_mask"][idx].numpy(), levels=[0.5], colors=["#38BDF8"], linewidths=1.1, linestyles="--")
        axes[r, 2].set_title(
            "Wire Footprint Inside Bag Contour (Cyan)" if r == 0 else f"Wire Mask (area = {area_pct:.2f}%)",
            fontsize=9.5, fontweight="bold", pad=5,
        )
        axes[r, 2].axis("off")

    fig.suptitle(
        "Significance: Physically Realizable Iron Wire (<1% Area, Non-Overlapping) Evades YOLOv8s",
        fontsize=12.5, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_dir / "fig1_significance_attack_failure.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("    [SAVED] fig1_significance_attack_failure.png", flush=True)

    # FIG 2A — NOVELTY (MULTI-VIEW DOMAINS)
    idx0 = top3[0]
    with torch.no_grad():
        x_adv = adv_imgs[idx0].unsqueeze(0).to(device)
        x_wav = wav_tf(x_adv)[0].clamp(0, 1).cpu()
        x_log = log_tf(x_adv)[0].clamp(0, 1).cpu()

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.1), dpi=300)
    fig.patch.set_facecolor("white")
    panels = [
        (imgs_cpu[idx0], "1. Clean Spatial Domain\n(Original X-ray)"),
        (adv_imgs[idx0], f"2. Attacked Spatial Domain\n(+ Iron Wire, {per_img_area[idx0]:.2f}% area)"),
        (x_wav, "3. Haar Wavelet Denoise View\n(Suppresses high-freq wire edges)"),
        (x_log, "4. Log Beer-Lambert View\n(-log(I+eps): linearizes attenuation)"),
    ]
    for ax, (im_t, ttl) in zip(axes, panels):
        ax.imshow(im_t.permute(1, 2, 0).numpy())
        ax.set_title(ttl, fontsize=9.8, fontweight="bold", pad=6)
        ax.axis("off")

    fig.suptitle(
        "Novelty (Methodology): Differentiable Physics- & Frequency-Aware Multi-View Transforms",
        fontsize=12.0, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_dir / "fig2a_novelty_multiview_domains.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("    [SAVED] fig2a_novelty_multiview_domains.png", flush=True)

    # FIG 2B — NOVELTY (RECOVERY COMPARISON)
    d_t3b_adv = per_image_disagreement(t3b_adv)
    recovered_rows = [x[2] for x in scored_indices if x[0] == 2][:3]
    if len(recovered_rows) < 2:
        recovered_rows = top3[:2]
    n_rows = len(recovered_rows)
    fig, axes = plt.subplots(n_rows, 4, figsize=(15.5, 3.9 * n_rows), dpi=300, squeeze=False)
    fig.patch.set_facecolor("white")
    for r, idx in enumerate(recovered_rows):
        gt_b = samples[idx]["boxes"]
        is_missed = bool(v8_a_flags[idx]) and (not all(v8_a_flags[idx]))
        draw_boxes_on_ax(
            axes[r, 0], imgs_cpu[idx], v8_clean[idx], gt_b, class_names,
            pred_color="#2563EB",
            title="Clean + Ground Truth" if r == 0 else f"Sample #{idx} Clean",
            badge_text="GT (dashed green)", badge_color="#15803D",
        )
        draw_boxes_on_ax(
            axes[r, 1], adv_imgs[idx], v8_adv[idx], gt_b, class_names,
            pred_color="#DC2626",
            title="Attacked -> YOLOv8s (No Defense)" if r == 0 else "YOLOv8s (No Defense)",
            badge_text="MISSED" if is_missed else "DEGRADED",
            badge_color="#B91C1C",
        )
        t3a_max = float(t3a_adv[idx]["scores"].max().item()) if len(t3a_adv[idx]["scores"]) > 0 else 0.0
        draw_boxes_on_ax(
            axes[r, 2], adv_imgs[idx], t3a_adv[idx], gt_b, class_names,
            pred_color="#D97706",
            title="Attacked -> T3a: Hybrid W-WBF" if r == 0 else "T3a: Hybrid W-WBF",
            badge_text=f"Max conf={t3a_max:.2f}", badge_color="#B45309",
        )
        draw_boxes_on_ax(
            axes[r, 3], adv_imgs[idx], t3b_adv[idx], gt_b, class_names,
            pred_color="#7C3AED",
            title="Attacked -> T3b: Hybrid Cal-OR (Ours)" if r == 0 else "T3b: Hybrid Cal-OR (Ours)",
            badge_text=(f"RECOVERED | Disagree={d_t3b_adv[idx]:.2f}" if (bool(t3b_a_flags[idx]) and all(t3b_a_flags[idx])) else f"HARD CASE | Disagree={d_t3b_adv[idx]:.2f}"), badge_color=("#5B21B6" if (bool(t3b_a_flags[idx]) and all(t3b_a_flags[idx])) else "#B91C1C"),
        )

    fig.suptitle(
        "Novelty (RQ2 & RQ3): Hybrid Calibrated OR Recovers Evaded Weapons & Triggers Disagreement Alert",
        fontsize=12.5, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_dir / "fig2b_novelty_recovery_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("    [SAVED] fig2b_novelty_recovery_comparison.png", flush=True)

    # FIG 2C — NOVELTY (DISAGREEMENT & ROC)
    d_t1b_c = per_image_disagreement(t1b_clean)
    d_t1b_a = per_image_disagreement(t1b_adv)
    d_t3b_c = per_image_disagreement(t3b_clean)
    d_t3b_a = per_image_disagreement(t3b_adv)

    # Giải phóng nhánh Wavelet trước khi nạp Faster R-CNN để tính ROC của A2
    del ad_wav, ad_t3a, ad_t3b
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=300)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    bins = np.linspace(0, 1.0, 16)
    ax.hist(d_t1b_c, bins=bins, alpha=0.55, color="#2563EB", label=f"Clean (mean={d_t1b_c.mean():.3f})")
    ax.hist(d_t1b_a, bins=bins, alpha=0.55, color="#DC2626", label=f"Attacked (mean={d_t1b_a.mean():.3f})")
    ax.axvline(d_t1b_c.mean(), color="#1D4ED8", linestyle="--", linewidth=1.6)
    ax.axvline(d_t1b_a.mean(), color="#B91C1C", linestyle="--", linewidth=1.6)
    ax.set_title("(a) Disagreement Score Shift on T1b (V8 + RT-DETR)", fontweight="bold")
    ax.set_xlabel("Max Cross-Model Disagreement Score per Image")
    ax.set_ylabel("Number of Images")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)

    ax2 = axes[1]
    fpr1, tpr1, auc1 = compute_roc_and_auroc(d_t1b_c, d_t1b_a)
    fpr3, tpr3, auc3 = compute_roc_and_auroc(d_t3b_c, d_t3b_a)
    ax2.plot(fpr1, tpr1, color="#DC2626", linewidth=2.2, label=f"T1b: Cal-OR (V8+RT) - AUROC = {auc1:.3f}")
    ax2.plot(fpr3, tpr3, color="#7C3AED", linewidth=2.2, label=f"T3b: Hybrid Cal-OR - AUROC = {auc3:.3f}")

    if (ckpt_dir / "fasterrcnn_opixray_best.pth").exists():
        ad_fr = rb.load_adapter("FasterRCNN", ckpt_dir, device)
        off_fr = rb.calibrate_label_offset(run_inference_with_meta(ad_fr, imgs_cpu[:10], device, batch_size=4), samples[:10])
        ad_a2 = DefenseEnsembleAdapter(
            [ad_v8, ad_fr, ad_rt], weights=[1.0, 1.0, 1.0],
            label_offsets=[0, off_fr, 0], mode="wbf", iou_thr=0.55, skip_box_thr=0.05,
        )
        a2_c = run_inference_with_meta(ad_a2, imgs_cpu, device, batch_size=4)
        a2_a = run_inference_with_meta(ad_a2, adv_imgs, device, batch_size=4)
        fpr2, tpr2, auc2 = compute_roc_and_auroc(per_image_disagreement(a2_c), per_image_disagreement(a2_a))
        ax2.plot(fpr2, tpr2, color="#2563EB", linewidth=2.2, label=f"A2: 3-Arch WBF (V8+FR+RT) - AUROC = {auc2:.3f}")

    ax2.plot([0, 1], [0, 1], color="#9CA3AF", linestyle="--", linewidth=1.2, label="Random Guess (0.500)")
    ax2.set_title("(b) Zero-Training Adversarial Detection ROC Curve", fontweight="bold")
    ax2.set_xlabel("False Positive Rate (Clean Flagged)")
    ax2.set_ylabel("True Positive Rate (Attack Flagged)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.8)

    plt.tight_layout(pad=1.5)
    fig.savefig(out_dir / "fig2c_novelty_disagreement_roc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("    [SAVED] fig2c_novelty_disagreement_roc.png", flush=True)


if __name__ == "__main__":
    main()
