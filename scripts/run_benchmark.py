import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import torchvision.transforms.functional as TF
import yaml

from phys_adv.constraints import DEFAULT_XRAY_MATERIALS
from phys_adv.detectors import (
    FasterRCNNDetectorAdapter,
    RTDETRDetectorAdapter,
    VictimModelAdapter,
    YOLODetectorAdapter,
)
from phys_adv.eot_pgd import eot_pgd_physical_attack
from phys_adv.renderer import SUPPORTED_SHAPES

MODEL_NAMES = ["YOLOv8s", "YOLOv5su", "FasterRCNN", "RT-DETR-L"]
MODEL_DISPLAY = {
    "YOLOv8s": "YOLOv8s",
    "YOLOv5su": "YOLOv5su",
    "FasterRCNN": "Faster R-CNN",
    "RT-DETR-L": "RT-DETR-L",
}
CLASS_NAMES = [
    "Folding_Knife",
    "Multi-tool_Knife",
    "Scissor",
    "Straight_Knife",
    "Utility_Knife",
]
MATERIAL_VI = {
    "opaque_heavy_metal": "Kim loại siêu đặc (Chì/Vonfram)",
    "iron_heavy_metal": "Kim loại nặng (Sắt/Thép)",
    "ceramic_zirconia": "Gốm mật độ cao (Zirconia)",
    "aluminum_alloy": "Hợp kim nhẹ (Nhôm)",
    "gfrp_glass": "Thủy tinh / GFRP",
    "cfrp_composite": "Composite sợi carbon (CFRP)",
    "organic_plastic": "Nhựa / Hữu cơ",
}
SHAPE_VI = {
    "bezier_wire": r"Dây cong Bézier (\texttt{bezier\_wire})",
    "stick": r"Thanh thẳng (\texttt{stick})",
    "l_shape": r"Thanh chữ L (\texttt{l\_shape})",
    "capsule": r"Viên nang (\texttt{capsule})",
    "ring": r"Vòng rỗng (\texttt{ring})",
    "hollow_box": r"Khung chữ nhật rỗng (\texttt{hollow\_box})",
    "box": r"Khối chữ nhật (\texttt{box})",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_test_samples(yaml_path: str) -> List[Dict]:
    cfg_path = Path(yaml_path)
    cfg = yaml.safe_load(cfg_path.read_text())
    base = Path(cfg.get("path", cfg_path.parent))
    if not base.is_absolute():
        base = (cfg_path.parent / base).resolve()

    img_dir = base / cfg.get("test", "images/test")
    lbl_dir = Path(str(img_dir).replace("images", "labels"))
    exts = {".jpg", ".jpeg", ".png", ".bmp"}

    samples = []
    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in exts:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        boxes, labels = [], []
        for line in lbl_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
            x1 = max(0.0, min(1.0, xc - w / 2.0))
            y1 = max(0.0, min(1.0, yc - h / 2.0))
            x2 = max(0.0, min(1.0, xc + w / 2.0))
            y2 = max(0.0, min(1.0, yc + h / 2.0))
            if (x2 - x1) > 1e-4 and (y2 - y1) > 1e-4:
                boxes.append([x1, y1, x2, y2])
                labels.append(cls_id)
        if boxes:
            samples.append(
                {
                    "path": img_path,
                    "stem": img_path.stem,
                    "boxes": torch.tensor(boxes, dtype=torch.float32),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )
    return samples


def select_stratified(samples: List[Dict], num_images: int, seed: int = 42) -> List[Dict]:
    if num_images <= 0 or num_images >= len(samples):
        return list(samples)
    rng = random.Random(seed)
    buckets: Dict[int, List[Dict]] = {}
    for s in samples:
        c = int(s["labels"][0].item())
        buckets.setdefault(c, []).append(s)
    for c in buckets:
        rng.shuffle(buckets[c])

    selected: List[Dict] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < num_images and any(buckets.values()):
        c = keys[idx % len(keys)]
        if buckets[c]:
            selected.append(buckets[c].pop())
        idx += 1
    return selected


def load_image_tensor(path: Path, img_size: int) -> torch.Tensor:
    with Image.open(path) as im:
        im = im.convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        return TF.to_tensor(im)


def load_adapter(model_name: str, ckpt_dir: Path, device: torch.device) -> VictimModelAdapter:
    if model_name == "YOLOv8s":
        from ultralytics import YOLO
        m = YOLO(str(ckpt_dir / "yolov8s_opixray_best.pt")).model.to(device)
        return YOLODetectorAdapter(m, yolo_format="yolov8")
    if model_name == "YOLOv5su":
        from ultralytics import YOLO
        m = YOLO(str(ckpt_dir / "yolov5su_opixray_best.pt")).model.to(device)
        return YOLODetectorAdapter(m, yolo_format="yolov5u")
    if model_name == "RT-DETR-L":
        from ultralytics import RTDETR
        m = RTDETR(str(ckpt_dir / "rtdetr_l_opixray_best.pt")).model.to(device)
        return RTDETRDetectorAdapter(m, input_size=(640, 640))
    if model_name == "FasterRCNN":
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        m = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=6)
        ckpt = torch.load(ckpt_dir / "fasterrcnn_opixray_best.pth", map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        m.load_state_dict(state, strict=False)
        m = m.to(device)
        return FasterRCNNDetectorAdapter(m, conf_thresh=0.25)
    raise ValueError(f"Không hỗ trợ mô hình: {model_name}")


def box_iou_matrix(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=torch.float32)
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter + 1e-9
    return inter / union


@torch.no_grad()
def run_inference(
    adapter: VictimModelAdapter,
    imgs_cpu: List[torch.Tensor],
    device: torch.device,
    batch_size: int = 8,
) -> List[Dict[str, torch.Tensor]]:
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
            outputs.append(item)
    return outputs


def calibrate_label_offset(preds: List[Dict], samples: List[Dict]) -> int:
    m0, m1 = 0, 0
    for p, s in zip(preds, samples):
        if "labels" not in p or p["boxes"].numel() == 0:
            continue
        keep = p["scores"] >= 0.25
        if not keep.any():
            continue
        pb = p["boxes"][keep]
        pl = p["labels"][keep]
        iou = box_iou_matrix(pb, s["boxes"])
        max_iou, gt_idx = iou.max(dim=1)
        for j in range(pb.shape[0]):
            if max_iou[j] >= 0.5:
                gl = int(s["labels"][gt_idx[j]].item())
                if int(pl[j].item()) == gl:
                    m0 += 1
                if int(pl[j].item()) - 1 == gl:
                    m1 += 1
    return -1 if m1 > m0 else 0


def compute_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_metrics(
    preds: List[Dict],
    samples: List[Dict],
    label_offset: int = 0,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.5,
) -> Dict:
    has_labels = any("labels" in p and p["labels"].numel() > 0 for p in preds)
    num_classes = len(CLASS_NAMES)
    aps = []

    if has_labels:
        for c in range(num_classes):
            gt_by_img = {}
            n_gt = 0
            for img_i, s in enumerate(samples):
                mask = s["labels"] == c
                b = s["boxes"][mask]
                gt_by_img[img_i] = (b, np.zeros(b.shape[0], dtype=bool))
                n_gt += b.shape[0]
            if n_gt == 0:
                continue

            c_preds = []
            for img_i, p in enumerate(preds):
                if p["boxes"].numel() == 0 or "labels" not in p:
                    continue
                pl = p["labels"] + label_offset
                keep = (pl == c) & (p["scores"] >= 0.01)
                if not keep.any():
                    continue
                for box, sc in zip(p["boxes"][keep], p["scores"][keep]):
                    c_preds.append((float(sc.item()), img_i, box))

            if not c_preds:
                aps.append(0.0)
                continue
            c_preds.sort(key=lambda x: x[0], reverse=True)
            tp = np.zeros(len(c_preds), dtype=np.float64)
            fp = np.zeros(len(c_preds), dtype=np.float64)
            for k, (_, img_i, box) in enumerate(c_preds):
                gb, matched = gt_by_img[img_i]
                if gb.shape[0] == 0:
                    fp[k] = 1.0
                    continue
                ious = box_iou_matrix(box.unsqueeze(0), gb)[0].numpy()
                best_j = int(np.argmax(ious))
                if ious[best_j] >= iou_thresh and not matched[best_j]:
                    tp[k] = 1.0
                    matched[best_j] = True
                else:
                    fp[k] = 1.0
            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            rec = cum_tp / float(n_gt)
            prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
            aps.append(compute_ap(rec, prec))
    else:
        gt_by_img = {i: (s["boxes"], np.zeros(s["boxes"].shape[0], dtype=bool)) for i, s in enumerate(samples)}
        n_gt = sum(s["boxes"].shape[0] for s in samples)
        all_preds = []
        for img_i, p in enumerate(preds):
            keep = p["scores"] >= 0.01
            for box, sc in zip(p["boxes"][keep], p["scores"][keep]):
                all_preds.append((float(sc.item()), img_i, box))
        all_preds.sort(key=lambda x: x[0], reverse=True)
        tp = np.zeros(len(all_preds), dtype=np.float64)
        fp = np.zeros(len(all_preds), dtype=np.float64)
        for k, (_, img_i, box) in enumerate(all_preds):
            gb, matched = gt_by_img[img_i]
            ious = box_iou_matrix(box.unsqueeze(0), gb)[0].numpy()
            best_j = int(np.argmax(ious))
            if ious[best_j] >= iou_thresh and not matched[best_j]:
                tp[k] = 1.0
                matched[best_j] = True
            else:
                fp[k] = 1.0
        if n_gt > 0 and all_preds:
            cum_tp, cum_fp = np.cumsum(tp), np.cumsum(fp)
            aps.append(compute_ap(cum_tp / n_gt, cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)))

    map50 = float(np.mean(aps) * 100.0) if aps else 0.0

    # Precision, Recall (class-aware if available) & Hiding flags (class-agnostic security hiding)
    total_tp, total_fp, total_gt = 0, 0, 0
    matched_confs = []
    gt_detected_flags = []
    per_img_max_conf = []

    for p, s in zip(preds, samples):
        gb = s["boxes"]
        gl = s["labels"]
        n_g = gb.shape[0]
        total_gt += n_g

        keep = p["scores"] >= conf_thresh
        pb = p["boxes"][keep]
        ps = p["scores"][keep]
        pl = (p["labels"][keep] + label_offset) if ("labels" in p and p["labels"].numel() > 0) else None

        # 1) Hiding flag: có bất kỳ hộp dự đoán nào (conf>=0.25, IoU>=0.5) đè lên vật cấm không
        flags = [False] * n_g
        best_c_img = 0.0
        if pb.shape[0] > 0:
            ious = box_iou_matrix(pb, gb)
            for gi in range(n_g):
                hits = ious[:, gi] >= iou_thresh
                if hits.any():
                    flags[gi] = True
                    best_c_img = max(best_c_img, float(ps[hits].max().item()))
        gt_detected_flags.append(flags)
        per_img_max_conf.append(best_c_img)

        # 2) Precision / Recall chuẩn tại conf_thresh
        if pb.shape[0] == 0:
            continue
        order = torch.argsort(ps, descending=True)
        pb, ps = pb[order], ps[order]
        if pl is not None:
            pl = pl[order]
        used = np.zeros(n_g, dtype=bool)
        ious_all = box_iou_matrix(pb, gb).numpy()
        for pi in range(pb.shape[0]):
            best_j, best_iou = -1, iou_thresh
            for gi in range(n_g):
                if used[gi]:
                    continue
                if pl is not None and int(pl[pi].item()) != int(gl[gi].item()):
                    continue
                if ious_all[pi, gi] >= best_iou:
                    best_iou = ious_all[pi, gi]
                    best_j = gi
            if best_j >= 0:
                used[best_j] = True
                total_tp += 1
                matched_confs.append(float(ps[pi].item()))
            else:
                total_fp += 1

    precision = (total_tp / (total_tp + total_fp) * 100.0) if (total_tp + total_fp) > 0 else 0.0
    recall = (total_tp / total_gt * 100.0) if total_gt > 0 else 0.0
    avg_conf = float(np.mean(matched_confs) * 100.0) if matched_confs else 0.0

    return {
        "map50": map50,
        "precision": precision,
        "recall": recall,
        "avg_conf": avg_conf,
        "gt_detected_flags": gt_detected_flags,
        "per_img_max_conf": per_img_max_conf,
    }


def compute_asr(clean_flags: List[List[bool]], adv_flags: List[List[bool]]) -> float:
    n_clean, n_hidden = 0, 0
    for cf, af in zip(clean_flags, adv_flags):
        for c, a in zip(cf, af):
            if c:
                n_clean += 1
                if not a:
                    n_hidden += 1
    return (n_hidden / n_clean * 100.0) if n_clean > 0 else 0.0


def generate_adv_dataset(
    adapter: VictimModelAdapter,
    imgs_cpu: List[torch.Tensor],
    samples: List[Dict],
    shape_type: str,
    material_name: str,
    device: torch.device,
    batch_size: int,
    steps: int,
    eot_samples: int,
    num_restarts: int,
    max_area: float,
    num_objects: int = 2,
) -> Tuple[List[torch.Tensor], List[float]]:
    adv_imgs: List[torch.Tensor] = []
    areas: List[float] = []
    n = len(imgs_cpu)
    for i in range(0, n, batch_size):
        x_b = torch.stack(imgs_cpu[i : i + batch_size]).to(device)
        gt_b = [s["boxes"].to(device) for s in samples[i : i + batch_size]]
        x_adv, _, stats = eot_pgd_physical_attack(
            victim=adapter,
            x=x_b,
            gt_boxes_list=gt_b,
            shape_type=shape_type,
            material_type=[material_name] * num_objects,
            num_objects=num_objects,
            steps=steps,
            eot_samples=eot_samples,
            num_restarts=num_restarts,
            max_area=max_area,
            profile_25d=True,
            use_mask_overlap=True,
            eval_eot_samples=max(1, eot_samples),
        )
        area_val = float(stats.get("area_ratio", 0.0)) * 100.0
        for j in range(x_adv.size(0)):
            adv_imgs.append(x_adv[j].detach().cpu().clamp(0.0, 1.0))
            areas.append(area_val)
    return adv_imgs, areas


def draw_detections(
    img_tensor: torch.Tensor,
    pred: Dict,
    label_offset: int,
    out_path: Path,
    conf_thresh: float = 0.25,
    box_color: Tuple[int, int, int] = (220, 30, 30),
    gt_boxes: Optional[torch.Tensor] = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = TF.to_pil_image(img_tensor.clamp(0.0, 1.0))
    W, H = im.size
    draw = ImageDraw.Draw(im)

    if gt_boxes is not None and gt_boxes.numel() > 0:
        for b in gt_boxes:
            x1, y1, x2, y2 = (b[0].item() * W, b[1].item() * H, b[2].item() * W, b[3].item() * H)
            draw.rectangle([x1, y1, x2, y2], outline=(40, 190, 60), width=2)

    keep = pred["scores"] >= conf_thresh
    pb = pred["boxes"][keep]
    ps = pred["scores"][keep]
    pl = (pred["labels"][keep] + label_offset) if ("labels" in pred and pred["labels"].numel() > 0) else None

    if pb.shape[0] > 0:
        order = torch.argsort(ps, descending=True)[:10]
        for idx in order:
            b = pb[idx]
            sc = float(ps[idx].item())
            x1, y1, x2, y2 = (b[0].item() * W, b[1].item() * H, b[2].item() * W, b[3].item() * H)
            draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)
            cls_txt = "Weapon"
            if pl is not None:
                cid = int(pl[idx].item())
                if 0 <= cid < len(CLASS_NAMES):
                    cls_txt = CLASS_NAMES[cid]
            text = f"{cls_txt} {sc:.2f}"
            ty = max(2, y1 - 16)
            draw.rectangle([x1, ty, min(W - 1, x1 + len(text) * 7 + 6), ty + 15], fill=box_color)
            draw.text((x1 + 3, ty + 2), text, fill=(255, 255, 255))

    im.save(out_path)


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def export_latex_tables(bench_dir: Path) -> None:
    tdir = bench_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    # 1. Clean baseline
    clean_csv = bench_dir / "clean_baseline.csv"
    if clean_csv.exists():
        rows = list(csv.DictReader(clean_csv.open(encoding="utf-8")))
        lines = [
            r"\begin{tabular}{@{}lcccc@{}}",
            r"\toprule",
            r"\textbf{Mô hình} & \textbf{mAP@50 (\%)} & \textbf{Precision (\%)} & \textbf{Recall (\%)} & \textbf{Avg Conf (\%)} \\",
            r"\midrule",
        ]
        for r in rows:
            name = MODEL_DISPLAY.get(r["model"], r["model"])
            lines.append(
                f"\\textbf{{{name}}} & {float(r['map50']):.2f} & {float(r['precision']):.2f} & "
                f"{float(r['recall']):.2f} & {float(r['avg_conf']):.2f} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}"]
        (tdir / "clean_baseline.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. Exp 1: Materials
    mat_csv = bench_dir / "exp1_materials.csv"
    if mat_csv.exists():
        rows = list(csv.DictReader(mat_csv.open(encoding="utf-8")))
        rows.sort(key=lambda r: float(r["asr"]), reverse=True)
        lines = [
            r"\begin{tabular}{@{}lcccc@{}}",
            r"\toprule",
            r"\textbf{Vật liệu} & \textbf{Clean mAP@50} & \textbf{Adv mAP@50} & \textbf{$\Delta$ mAP (\%)} & \textbf{ASR (\%)} \\",
            r"\midrule",
        ]
        for i, r in enumerate(rows):
            label = MATERIAL_VI.get(r["material"], r["material"].replace("_", r"\_"))
            dm = f"{float(r['delta_map']):.2f}"
            asr = f"{float(r['asr']):.2f}"
            if i == 0:
                lines.append(
                    f"\\textbf{{{label}}} & {float(r['clean_map50']):.2f} & {float(r['adv_map50']):.2f} & "
                    f"\\textcolor{{red!75!black}}{{\\textbf{{{dm}}}}} & \\textcolor{{red!75!black}}{{\\textbf{{{asr}}}}} \\\\"
                )
            else:
                lines.append(
                    f"{label} & {float(r['clean_map50']):.2f} & {float(r['adv_map50']):.2f} & {dm} & {asr} \\\\"
                )
        lines += [r"\bottomrule", r"\end{tabular}"]
        (tdir / "exp1_materials.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. Exp 2: Shapes
    shp_csv = bench_dir / "exp2_shapes.csv"
    if shp_csv.exists():
        rows = list(csv.DictReader(shp_csv.open(encoding="utf-8")))
        rows.sort(key=lambda r: float(r["asr"]), reverse=True)
        lines = [
            r"\begin{tabular}{@{}lcccc@{}}",
            r"\toprule",
            r"\textbf{Hình dạng} & \textbf{Diện tích TB (\%)} & \textbf{Adv mAP@50} & \textbf{$\Delta$ mAP (\%)} & \textbf{ASR (\%)} \\",
            r"\midrule",
        ]
        for i, r in enumerate(rows):
            label = SHAPE_VI.get(r["shape"], r["shape"].replace("_", r"\_"))
            dm = f"{float(r['delta_map']):.2f}"
            asr = f"{float(r['asr']):.2f}"
            if i == 0:
                lines.append(
                    f"\\textbf{{{label}}} & {float(r['mean_area_pct']):.2f} & {float(r['adv_map50']):.2f} & "
                    f"\\textcolor{{red!75!black}}{{\\textbf{{{dm}}}}} & \\textcolor{{red!75!black}}{{\\textbf{{{asr}}}}} \\\\"
                )
            else:
                lines.append(
                    f"{label} & {float(r['mean_area_pct']):.2f} & {float(r['adv_map50']):.2f} & {dm} & {asr} \\\\"
                )
        lines += [r"\bottomrule", r"\end{tabular}"]
        (tdir / "exp2_shapes.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 4. Exp 3: Transfer 4x4
    tr_csv = bench_dir / "exp3_transfer_asr.csv"
    if tr_csv.exists():
        rows = list(csv.DictReader(tr_csv.open(encoding="utf-8")))
        lines = [
            r"\begin{tabular}{@{}lcccc@{}}",
            r"\toprule",
            r"\textbf{Nguồn $\backslash$ Đích} & \textbf{YOLOv8s} & \textbf{YOLOv5su} & \textbf{Faster R-CNN} & \textbf{RT-DETR-L} \\",
            r"\midrule",
        ]
        for r in rows:
            src = r["source"]
            cells = []
            for tgt in MODEL_NAMES:
                val = f"{float(r[tgt]):.2f}"
                if src == tgt:
                    cells.append(f"\\cellcolor{{blue!12}}\\textbf{{{val}}}")
                else:
                    cells.append(val)
            lines.append(f"\\textbf{{{MODEL_DISPLAY.get(src, src)}}} & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (tdir / "exp3_transfer_asr.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["clean", "materials", "shapes", "transfer", "export-tex"])
    parser.add_argument("--data", default="data/processed/detection_yolo/opixray.yaml")
    parser.add_argument("--ckpt-dir", default="artifacts/checkpoints/detection")
    parser.add_argument("--out-dir", default="artifacts/benchmarks")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--source-model", default="YOLOv8s", choices=MODEL_NAMES)
    parser.add_argument("--fixed-shape", default="bezier_wire")
    parser.add_argument("--fixed-material", default="iron_heavy_metal")
    parser.add_argument("--num-images", type=int, default=50)
    parser.add_argument("--clean-max-images", type=int, default=0, help="0 = toàn bộ tập test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--eot-samples", type=int, default=2)
    parser.add_argument("--num-restarts", type=int, default=1)
    parser.add_argument("--max-area", type=float, default=0.012)
    parser.add_argument("--num-objects", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "export-tex":
        export_latex_tables(out_dir)
        print(f">>> Đã xuất xong các bảng LaTeX tại: {out_dir / 'tables'}")
        return

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)

    all_samples = load_test_samples(args.data)
    print(f"[{args.mode}] Tổng ảnh test có nhãn hợp lệ: {len(all_samples)}", flush=True)

    if args.mode == "clean":
        eval_samples = select_stratified(all_samples, args.clean_max_images, seed=args.seed) if args.clean_max_images > 0 else all_samples
        print(f"[clean] Đang nạp {len(eval_samples)} ảnh test...", flush=True)
        imgs_cpu = [load_image_tensor(s["path"], args.img_size) for s in eval_samples]
        rows = []
        for mname in MODEL_NAMES:
            t0 = time.time()
            adapter = load_adapter(mname, ckpt_dir, device)
            bs = 4 if mname in ("FasterRCNN", "RT-DETR-L") else 16
            preds = run_inference(adapter, imgs_cpu, device, batch_size=bs)
            offset = calibrate_label_offset(preds, eval_samples)
            met = evaluate_metrics(preds, eval_samples, label_offset=offset)
            print(
                f"  [Clean] {mname:10s} (offset={offset:+d}) | mAP@50={met['map50']:.2f}% | "
                f"P={met['precision']:.2f}% | R={met['recall']:.2f}% | Conf={met['avg_conf']:.2f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )
            rows.append(
                {
                    "model": mname,
                    "n_images": len(eval_samples),
                    "map50": f"{met['map50']:.2f}",
                    "precision": f"{met['precision']:.2f}",
                    "recall": f"{met['recall']:.2f}",
                    "avg_conf": f"{met['avg_conf']:.2f}",
                }
            )
            del adapter
            torch.cuda.empty_cache()
        write_csv(out_dir / "clean_baseline.csv", ["model", "n_images", "map50", "precision", "recall", "avg_conf"], rows)
        return

    samples = select_stratified(all_samples, args.num_images, seed=args.seed)
    imgs_cpu = [load_image_tensor(s["path"], args.img_size) for s in samples]
    print(f"[{args.mode}] Đã chọn phân tầng {len(samples)} ảnh test (5 lớp).", flush=True)

    if args.mode == "materials":
        adapter = load_adapter(args.source_model, ckpt_dir, device)
        clean_preds = run_inference(adapter, imgs_cpu, device, batch_size=8)
        offset = calibrate_label_offset(clean_preds, samples)
        clean_met = evaluate_metrics(clean_preds, samples, label_offset=offset)
        print(f"[materials] Clean {args.source_model}: mAP@50={clean_met['map50']:.2f}% | R={clean_met['recall']:.2f}%", flush=True)

        rows = []
        for mat in DEFAULT_XRAY_MATERIALS.keys():
            t0 = time.time()
            adv_imgs, areas = generate_adv_dataset(
                adapter, imgs_cpu, samples, args.fixed_shape, mat, device,
                args.batch_size, args.steps, args.eot_samples, args.num_restarts, args.max_area, args.num_objects
            )
            adv_preds = run_inference(adapter, adv_imgs, device, batch_size=8)
            adv_met = evaluate_metrics(adv_preds, samples, label_offset=offset)
            asr = compute_asr(clean_met["gt_detected_flags"], adv_met["gt_detected_flags"])
            dmap = clean_met["map50"] - adv_met["map50"]
            mean_area = float(np.mean(areas))
            print(
                f"  [Mat] {mat:20s} | Clean={clean_met['map50']:.2f}% -> Adv={adv_met['map50']:.2f}% "
                f"(Δ={dmap:+.2f}%) | ASR={asr:.2f}% | Area={mean_area:.2f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )
            rows.append(
                {
                    "material": mat,
                    "shape": args.fixed_shape,
                    "mean_area_pct": f"{mean_area:.2f}",
                    "clean_map50": f"{clean_met['map50']:.2f}",
                    "adv_map50": f"{adv_met['map50']:.2f}",
                    "delta_map": f"{dmap:.2f}",
                    "asr": f"{asr:.2f}",
                }
            )
        write_csv(
            out_dir / "exp1_materials.csv",
            ["material", "shape", "mean_area_pct", "clean_map50", "adv_map50", "delta_map", "asr"],
            rows,
        )
        return

    if args.mode == "shapes":
        adapter = load_adapter(args.source_model, ckpt_dir, device)
        clean_preds = run_inference(adapter, imgs_cpu, device, batch_size=8)
        offset = calibrate_label_offset(clean_preds, samples)
        clean_met = evaluate_metrics(clean_preds, samples, label_offset=offset)
        print(f"[shapes] Clean {args.source_model}: mAP@50={clean_met['map50']:.2f}% | R={clean_met['recall']:.2f}%", flush=True)

        rows = []
        for shp in SUPPORTED_SHAPES:
            t0 = time.time()
            adv_imgs, areas = generate_adv_dataset(
                adapter, imgs_cpu, samples, shp, args.fixed_material, device,
                args.batch_size, args.steps, args.eot_samples, args.num_restarts, args.max_area, args.num_objects
            )
            adv_preds = run_inference(adapter, adv_imgs, device, batch_size=8)
            adv_met = evaluate_metrics(adv_preds, samples, label_offset=offset)
            asr = compute_asr(clean_met["gt_detected_flags"], adv_met["gt_detected_flags"])
            dmap = clean_met["map50"] - adv_met["map50"]
            mean_area = float(np.mean(areas))
            print(
                f"  [Shape] {shp:12s} | Area={mean_area:.2f}% | Clean={clean_met['map50']:.2f}% -> "
                f"Adv={adv_met['map50']:.2f}% (Δ={dmap:+.2f}%) | ASR={asr:.2f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )
            rows.append(
                {
                    "shape": shp,
                    "material": args.fixed_material,
                    "mean_area_pct": f"{mean_area:.2f}",
                    "clean_map50": f"{clean_met['map50']:.2f}",
                    "adv_map50": f"{adv_met['map50']:.2f}",
                    "delta_map": f"{dmap:.2f}",
                    "asr": f"{asr:.2f}",
                }
            )
        write_csv(
            out_dir / "exp2_shapes.csv",
            ["shape", "material", "mean_area_pct", "clean_map50", "adv_map50", "delta_map", "asr"],
            rows,
        )
        return

    if args.mode == "transfer":
        # Chạy clean inference trước trên cả 4 mô hình
        clean_cache = {}
        for mname in MODEL_NAMES:
            adapter = load_adapter(mname, ckpt_dir, device)
            bs_inf = 4 if mname in ("FasterRCNN", "RT-DETR-L") else 8
            preds = run_inference(adapter, imgs_cpu, device, batch_size=bs_inf)
            offset = calibrate_label_offset(preds, samples)
            met = evaluate_metrics(preds, samples, label_offset=offset)
            clean_cache[mname] = {"preds": preds, "offset": offset, "met": met}
            print(f"[transfer] Clean {mname:10s}: mAP@50={met['map50']:.2f}% | R={met['recall']:.2f}%", flush=True)
            del adapter
            torch.cuda.empty_cache()

        asr_rows, map_rows = [], []
        for src_name in MODEL_NAMES:
            t0 = time.time()
            src_adapter = load_adapter(src_name, ckpt_dir, device)
            bs_atk = 2 if src_name in ("FasterRCNN", "RT-DETR-L") else args.batch_size
            print(f"[transfer] Đang sinh mẫu đối kháng từ nguồn {src_name} (bs={bs_atk})...", flush=True)
            adv_imgs, areas = generate_adv_dataset(
                src_adapter, imgs_cpu, samples, args.fixed_shape, args.fixed_material, device,
                bs_atk, args.steps, args.eot_samples, args.num_restarts, args.max_area, args.num_objects
            )
            del src_adapter
            torch.cuda.empty_cache()

            row_asr = {"source": src_name}
            row_map = {"source": src_name}
            adv_preds_all = {}
            adv_mets_all = {}

            for tgt_name in MODEL_NAMES:
                tgt_adapter = load_adapter(tgt_name, ckpt_dir, device)
                bs_inf = 4 if tgt_name in ("FasterRCNN", "RT-DETR-L") else 8
                apreds = run_inference(tgt_adapter, adv_imgs, device, batch_size=bs_inf)
                amet = evaluate_metrics(apreds, samples, label_offset=clean_cache[tgt_name]["offset"])
                asr = compute_asr(clean_cache[tgt_name]["met"]["gt_detected_flags"], amet["gt_detected_flags"])
                row_asr[tgt_name] = f"{asr:.2f}"
                row_map[tgt_name] = f"{amet['map50']:.2f}"
                adv_preds_all[tgt_name] = apreds
                adv_mets_all[tgt_name] = amet
                del tgt_adapter
                torch.cuda.empty_cache()

            print(
                f"  [Transfer {src_name:10s}] ASR -> "
                + ", ".join(f"{k}={row_asr[k]}%" for k in MODEL_NAMES)
                + f" ({time.time()-t0:.1f}s)",
                flush=True,
            )
            asr_rows.append(row_asr)
            map_rows.append(row_map)

            # Xuất ảnh minh họa cho slide từ nguồn YOLOv8s
            if src_name == "YOLOv8s":
                figs_dir = out_dir / "figs"
                figs_dir.mkdir(parents=True, exist_ok=True)
                y8_clean_flags = clean_cache["YOLOv8s"]["met"]["gt_detected_flags"]
                y8_clean_conf = clean_cache["YOLOv8s"]["met"]["per_img_max_conf"]
                y8_adv_flags = adv_mets_all["YOLOv8s"]["gt_detected_flags"]
                y8_adv_conf = adv_mets_all["YOLOv8s"]["per_img_max_conf"]

                # Chọn ảnh tấn công thành công đẹp nhất (clean conf cao, adv bị ẩn hoàn toàn)
                succ_candidates = [
                    i for i in range(len(samples))
                    if any(y8_clean_flags[i]) and (not any(y8_adv_flags[i]))
                ]
                succ_candidates.sort(key=lambda i: y8_clean_conf[i], reverse=True)
                best_succ = succ_candidates[0] if succ_candidates else 0

                # Chọn ảnh minh họa chuyển giao (YOLOv8s miss nhưng RT-DETR hoặc FasterRCNN vẫn thấy)
                trans_candidates = [
                    i for i in succ_candidates
                    if any(adv_mets_all["RT-DETR-L"]["gt_detected_flags"][i])
                    or any(adv_mets_all["FasterRCNN"]["gt_detected_flags"][i])
                ]
                best_trans = trans_candidates[0] if trans_candidates else best_succ

                # Chọn ảnh tấn công thất bại (YOLOv8s vẫn phát hiện với conf cao nhất)
                fail_candidates = [
                    i for i in range(len(samples))
                    if any(y8_clean_flags[i]) and any(y8_adv_flags[i])
                ]
                fail_candidates.sort(key=lambda i: y8_adv_conf[i], reverse=True)
                best_fail = fail_candidates[0] if fail_candidates else min(1, len(samples) - 1)

                draw_detections(
                    imgs_cpu[best_succ], clean_cache["YOLOv8s"]["preds"][best_succ],
                    clean_cache["YOLOv8s"]["offset"], figs_dir / "sample_clean.png", box_color=(20, 110, 220)
                )
                draw_detections(
                    adv_imgs[best_succ], adv_preds_all["YOLOv8s"][best_succ],
                    clean_cache["YOLOv8s"]["offset"], figs_dir / "sample_adv.png", box_color=(220, 30, 30)
                )
                draw_detections(
                    adv_imgs[best_fail], adv_preds_all["YOLOv8s"][best_fail],
                    clean_cache["YOLOv8s"]["offset"], figs_dir / "failure_case.png", box_color=(220, 30, 30)
                )

                fname_map = {
                    "YOLOv8s": "trans_yolov8.png",
                    "YOLOv5su": "trans_yolov5.png",
                    "FasterRCNN": "trans_frcnn.png",
                    "RT-DETR-L": "trans_rtdetr.png",
                }
                for mname, fn in fname_map.items():
                    draw_detections(
                        adv_imgs[best_trans], adv_preds_all[mname][best_trans],
                        clean_cache[mname]["offset"], figs_dir / fn, box_color=(220, 30, 30)
                    )

                cls_idx = int(samples[best_succ]["labels"][0].item())
                vis_meta = {
                    "sample_success": {
                        "image": samples[best_succ]["stem"],
                        "class": CLASS_NAMES[cls_idx] if 0 <= cls_idx < len(CLASS_NAMES) else str(cls_idx),
                        "area_pct": round(areas[best_succ], 2),
                        "clean_conf": round(y8_clean_conf[best_succ], 2),
                        "adv_conf": round(y8_adv_conf[best_succ], 2),
                    },
                    "sample_transfer": {
                        "image": samples[best_trans]["stem"],
                        "detected_by": {m: any(adv_mets_all[m]["gt_detected_flags"][best_trans]) for m in MODEL_NAMES},
                    },
                    "sample_failure": {
                        "image": samples[best_fail]["stem"],
                        "adv_conf": round(y8_adv_conf[best_fail], 2),
                    },
                }
                (out_dir / "vis_metadata.json").write_text(json.dumps(vis_meta, indent=2), encoding="utf-8")
                print(">>> Đã lưu đầy đủ ảnh figs/*.png và vis_metadata.json", flush=True)

        write_csv(out_dir / "exp3_transfer_asr.csv", ["source"] + MODEL_NAMES, asr_rows)
        write_csv(out_dir / "exp3_transfer_map50.csv", ["source"] + MODEL_NAMES, map_rows)


if __name__ == "__main__":
    main()
