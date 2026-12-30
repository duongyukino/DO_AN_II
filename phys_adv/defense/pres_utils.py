from pathlib import Path
from typing import Dict, List, Optional, Sequence
import yaml
import numpy as np
import torch
import matplotlib.patches as patches

import run_benchmark as rb
from phys_adv.defense.fusion import weighted_boxes_fusion
from phys_adv.defense.ensemble import DefenseEnsembleAdapter


class CalibratedDefenseEnsembleAdapter(DefenseEnsembleAdapter):
    """Mở rộng DefenseEnsembleAdapter với score_scales cho Calibrated OR-rule."""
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


def image_gt_hit_flags(
    pred: Dict,
    sample: Dict,
    label_offset: int = 0,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.50,
) -> List[bool]:
    """Trả về danh sách cờ phát hiện đúng cho từng hộp GT trên một ảnh cụ thể."""
    gt_boxes = sample["boxes"].detach().cpu().float()
    gt_labels = sample["labels"].detach().cpu().long()
    if len(gt_boxes) == 0:
        return []
    if len(pred["scores"]) == 0:
        return [False] * len(gt_boxes)
    keep = pred["scores"].detach().cpu() >= conf_thresh
    if not keep.any():
        return [False] * len(gt_boxes)
    p_boxes = pred["boxes"].detach().cpu().float()[keep]
    p_labels = pred["labels"].detach().cpu().long()[keep] + int(label_offset)
    ious = rb.box_iou_matrix(gt_boxes, p_boxes)
    flags = []
    for g in range(len(gt_boxes)):
        same_cls = (p_labels == gt_labels[g])
        if not same_cls.any():
            flags.append(False)
        else:
            flags.append(bool(ious[g, same_cls].max().item() >= iou_thresh))
    return flags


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


def compute_roc_and_auroc(neg_scores: np.ndarray, pos_scores: np.ndarray):
    y_true = np.concatenate([np.zeros(len(neg_scores)), np.ones(len(pos_scores))])
    y_score = np.concatenate([neg_scores, pos_scores])
    thresholds = np.unique(y_score)[::-1]
    thresholds = np.concatenate([[thresholds[0] + 1e-6], thresholds, [thresholds[-1] - 1e-6]])
    tprs, fprs = [], []
    n_pos = max(int((y_true == 1).sum()), 1)
    n_neg = max(int((y_true == 0).sum()), 1)
    for thr in thresholds:
        pred = y_score >= thr
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        tprs.append(tp / n_pos)
        fprs.append(fp / n_neg)
    fprs = np.asarray(fprs)
    tprs = np.asarray(tprs)
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    auroc = float(trapz_fn(tprs, fprs))
    return fprs, tprs, auroc


def load_class_names(yaml_path: str) -> List[str]:
    cfg = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    names = cfg["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names.keys())]
    return list(names)


def compute_ap_all_points(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_per_class_ap50(
    preds: List[Dict],
    samples: List[Dict],
    num_classes: int,
    label_offset: int = 0,
    iou_thresh: float = 0.50,
) -> Dict[int, float]:
    aps = {}
    for c in range(num_classes):
        gt_by_img = {}
        n_gt = 0
        for idx, s in enumerate(samples):
            mask = (s["labels"].long() == c)
            boxes_c = s["boxes"][mask].float()
            gt_by_img[idx] = {"boxes": boxes_c, "used": torch.zeros(len(boxes_c), dtype=torch.bool)}
            n_gt += len(boxes_c)

        det_records = []
        for idx, p in enumerate(preds):
            if len(p["scores"]) == 0:
                continue
            lbls = p["labels"].long() + int(label_offset)
            mask = (lbls == c)
            if not mask.any():
                continue
            for b, sc in zip(p["boxes"][mask].float(), p["scores"][mask].float()):
                det_records.append((float(sc.item()), idx, b))

        if n_gt == 0:
            aps[c] = float("nan")
            continue
        if len(det_records) == 0:
            aps[c] = 0.0
            continue

        det_records.sort(key=lambda x: x[0], reverse=True)
        tp = np.zeros(len(det_records), dtype=np.float32)
        fp = np.zeros(len(det_records), dtype=np.float32)

        for k, (_, img_idx, box) in enumerate(det_records):
            gt_info = gt_by_img[img_idx]
            gt_boxes = gt_info["boxes"]
            if len(gt_boxes) == 0:
                fp[k] = 1.0
                continue
            ious = rb.box_iou_matrix(box.unsqueeze(0), gt_boxes)[0]
            best_iou, best_j = ious.max(dim=0)
            if best_iou.item() >= iou_thresh and not gt_info["used"][best_j].item():
                tp[k] = 1.0
                gt_info["used"][best_j] = True
            else:
                fp[k] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        rec = tp_cum / max(n_gt, 1)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        aps[c] = compute_ap_all_points(rec, prec) * 100.0
    return aps


def draw_boxes_on_ax(
    ax,
    img_tensor: torch.Tensor,
    pred: Optional[Dict],
    gt_boxes: Optional[torch.Tensor],
    class_names: List[str],
    label_offset: int = 0,
    conf_thresh: float = 0.25,
    pred_color: str = "#E11D48",
    title: str = "",
    badge_text: Optional[str] = None,
    badge_color: str = "#111827",
):
    img_np = img_tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    H, W = img_np.shape[:2]
    ax.imshow(img_np)

    if gt_boxes is not None and len(gt_boxes) > 0:
        for b in gt_boxes:
            x1, y1, x2, y2 = b.tolist()
            rect = patches.Rectangle(
                (x1 * W, y1 * H), (x2 - x1) * W, (y2 - y1) * H,
                linewidth=1.8, edgecolor="#16A34A", facecolor="none", linestyle="--",
            )
            ax.add_patch(rect)

    n_det = 0
    if pred is not None and len(pred["scores"]) > 0:
        for b, sc, lb in zip(pred["boxes"], pred["scores"], pred["labels"]):
            score_val = float(sc.item())
            if score_val < conf_thresh:
                continue
            n_det += 1
            x1, y1, x2, y2 = b.tolist()
            cls_id = int(lb.item()) + int(label_offset)
            cname = class_names[cls_id] if 0 <= cls_id < len(class_names) else f"cls{cls_id}"
            rect = patches.Rectangle(
                (x1 * W, y1 * H), (x2 - x1) * W, (y2 - y1) * H,
                linewidth=2.2, edgecolor=pred_color, facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                x1 * W + 2, max(y1 * H - 4, 14),
                f"{cname} {score_val:.2f}",
                fontsize=7.8, fontweight="bold", color="white",
                bbox=dict(facecolor=pred_color, edgecolor="none", pad=1.5, alpha=0.88),
            )

    if badge_text:
        ax.text(
            0.03, 0.04, badge_text, transform=ax.transAxes,
            fontsize=8.2, fontweight="bold", color="white", va="bottom", ha="left",
            bbox=dict(facecolor=badge_color, edgecolor="none", pad=3.0, alpha=0.90),
        )
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=5)
    ax.axis("off")
    return n_det
