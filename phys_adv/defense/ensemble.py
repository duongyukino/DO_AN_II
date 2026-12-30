from typing import Dict, List, Optional, Sequence
import numpy as np
import torch
import torch.nn as nn

from phys_adv.detectors import VictimModelAdapter
from phys_adv.defense.fusion import weighted_boxes_fusion


class TransformedDetectorAdapter(VictimModelAdapter):
    """
    Bọc một VictimModelAdapter kèm phép biến đổi tiền xử lý khả vi (Wavelet, Log Beer-Lambert, FFT).
    Dùng trực tiếp cho Multi-View Ensemble và truyền gradient xuyên suốt trong Adaptive EOT-PGD.
    """
    def __init__(self, base_adapter: VictimModelAdapter, transform: nn.Module) -> None:
        self.base_adapter = base_adapter
        self.transform = transform.eval()

    def attack_loss(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        return self.base_adapter.attack_loss(self.transform(images), labels=labels, gt_boxes=gt_boxes)

    @torch.no_grad()
    def is_attack_success(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        return self.base_adapter.is_attack_success(self.transform(images), labels=labels, gt_boxes=gt_boxes)

    @torch.no_grad()
    def predict_detections(
        self,
        images: torch.Tensor,
        conf_thresh: Optional[float] = None,
        iou_thresh: float = 0.45,
        max_det: int = 100,
    ) -> List[Dict[str, torch.Tensor]]:
        return self.base_adapter.predict_detections(
            self.transform(images),
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            max_det=max_det,
        )


class DefenseEnsembleAdapter(VictimModelAdapter):
    """
    Bộ bọc phòng thủ Ensemble hoàn chỉnh (WBF / OR-rule + Disagreement Score).
    - Tự chuẩn hóa label_offset về hệ 0-based (0..4) trước khi hợp nhất hộp khung.
    - Tương thích 100% với run_inference, evaluate_metrics và eot_pgd_physical_attack (Adaptive Attack).
    """
    def __init__(
        self,
        adapters: Sequence[VictimModelAdapter],
        weights: Optional[Sequence[float]] = None,
        label_offsets: Optional[Sequence[int]] = None,
        mode: str = "wbf",
        iou_thr: float = 0.55,
        skip_box_thr: float = 0.05,
        conf_thresh: float = 0.25,
    ) -> None:
        assert len(adapters) >= 2, "Ensemble cần ít nhất 2 mô hình thành phần."
        assert mode in ("wbf", "or"), f"mode không hợp lệ: {mode}"
        self.adapters = list(adapters)
        self.weights = list(weights) if weights is not None else [1.0] * len(self.adapters)
        self.label_offsets = list(label_offsets) if label_offsets is not None else [0] * len(self.adapters)
        self.mode = mode
        self.iou_thr = float(iou_thr)
        self.skip_box_thr = float(skip_box_thr)
        self.conf_thresh = float(conf_thresh)

        w_sum = sum(self.weights)
        self._norm_weights = [w / max(w_sum, 1e-9) for w in self.weights]

    def attack_loss(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        total_loss = None
        for adapter, w in zip(self.adapters, self._norm_weights):
            loss_i = adapter.attack_loss(images, labels=labels, gt_boxes=gt_boxes)
            weighted = w * loss_i
            total_loss = weighted if total_loss is None else (total_loss + weighted)
        return total_loss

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
                boxes_list.append(boxes[valid])
                scores_list.append(scores[valid])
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

            f_boxes = f_boxes[:max_det]
            f_scores = f_scores[:max_det]
            f_labels = f_labels[:max_det]
            f_disagree = f_disagree[:max_det]

            fused_outputs.append({
                "boxes": torch.from_numpy(f_boxes).to(device=device, dtype=torch.float32),
                "scores": torch.from_numpy(f_scores).to(device=device, dtype=torch.float32),
                "labels": torch.from_numpy(f_labels).to(device=device, dtype=torch.long),
                "disagreement": torch.from_numpy(f_disagree).to(device=device, dtype=torch.float32),
            })
        return fused_outputs

    @torch.no_grad()
    def is_attack_success(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        preds = self.predict_detections(images, conf_thresh=self.conf_thresh)
        flags = [len(p["scores"]) == 0 or float(p["scores"].max().item()) < self.conf_thresh for p in preds]
        return torch.tensor(flags, dtype=torch.bool, device=images.device)
