from abc import ABC, abstractmethod
from collections import OrderedDict
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchvision.ops import nms as tv_nms
except Exception:  # pragma: no cover
    tv_nms = None


def _freeze_module(model: nn.Module) -> None:
    """Đặt chế độ eval và tắt tính gradient cho toàn bộ trọng số mô hình nạn nhân."""
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)


def _is_prob_tensor(t: torch.Tensor, tol: float = 1e-4) -> bool:
    """Nhận diện tensor đã nằm trong miền xác suất [0, 1] hay còn là raw logits."""
    with torch.no_grad():
        if t.numel() == 0:
            return True
        return bool((t.min().item() >= -tol) and (t.max().item() <= 1.0 + tol))


def _cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(dim=-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def _nms_boxes(boxes: torch.Tensor, scores: torch.Tensor, iou_thresh: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    if tv_nms is not None:
        return tv_nms(boxes, scores, iou_thresh)

    # Bản dự phòng thuần PyTorch nếu không có torchvision.ops.nms
    order = scores.argsort(descending=True)
    keep: List[int] = []
    while order.numel() > 0:
        idx = int(order[0].item())
        keep.append(idx)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.maximum(boxes[idx, 0], boxes[rest, 0])
        yy1 = torch.maximum(boxes[idx, 1], boxes[rest, 1])
        xx2 = torch.minimum(boxes[idx, 2], boxes[rest, 2])
        yy2 = torch.minimum(boxes[idx, 3], boxes[rest, 3])
        inter = torch.clamp(xx2 - xx1, min=0.0) * torch.clamp(yy2 - yy1, min=0.0)
        area_i = (boxes[idx, 2] - boxes[idx, 0]).clamp(min=0.0) * (
            boxes[idx, 3] - boxes[idx, 1]
        ).clamp(min=0.0)
        area_r = (boxes[rest, 2] - boxes[rest, 0]).clamp(min=0.0) * (
            boxes[rest, 3] - boxes[rest, 1]
        ).clamp(min=0.0)
        iou = inter / (area_i + area_r - inter + 1e-8)
        order = rest[iou <= iou_thresh]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def _suppression_loss_from_logits(
    logits: torch.Tensor,
    target_logit: float = -1.35,
    beta: float = 3.0,
    lse_temp: float = 5.0,
) -> torch.Tensor:
    """Hàm mất mát ẩn vật thể trơn trên tensor logit (B, N) hoặc 1D (N,)."""
    excess = F.softplus(logits - target_logit, beta=beta)
    if excess.ndim == 1:
        if excess.numel() == 0:
            return torch.zeros((), device=logits.device, dtype=logits.dtype)
        lse_excess = torch.logsumexp(excess * lse_temp, dim=0) / lse_temp
        max_excess = excess.max()
        return 0.75 * max_excess + 0.25 * lse_excess

    lse_excess = torch.logsumexp(excess * lse_temp, dim=1) / lse_temp
    max_excess, _ = excess.max(dim=1)
    return 0.75 * max_excess + 0.25 * lse_excess


class VictimModelAdapter(ABC):
    """Giao diện chuẩn hóa đầu ra giữa mô hình phân loại và các kiến trúc phát hiện vật thể."""

    @abstractmethod
    def attack_loss(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Trả về tensor loss kích thước (B,) cần tối thiểu hóa."""

    @torch.no_grad()
    @abstractmethod
    def is_attack_success(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Trả về tensor bool kích thước (B,) đánh dấu mẫu tấn công thành công."""

    @torch.no_grad()
    def predict_detections(
        self,
        images: torch.Tensor,
        conf_thresh: Optional[float] = None,
        iou_thresh: float = 0.45,
        max_det: int = 100,
    ) -> List[Dict[str, torch.Tensor]]:
        """Trả về danh sách dự đoán theo từng ảnh để tính mAP@0.5 / Recall@0.25.

        Mỗi phần tử gồm:
          - boxes:  (K, 4) dạng xyxy chuẩn hóa trong [0, 1]
          - scores: (K,)   điểm tin cậy trong [0, 1]
          - labels: (K,)   chỉ số lớp 0..C-1
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} không hỗ trợ predict_detections."
        )


class ClassifierVictimAdapter(VictimModelAdapter):
    """Bọc mô hình phân loại của Đồ án 1 (SimpleCNN / YOLOv5-cls / ResNet)."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        _freeze_module(self.model)

    def attack_loss(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        assert labels is not None, "ClassifierVictimAdapter yêu cầu truyền nhãn `labels`."
        logits = self.model(images)
        return -F.cross_entropy(logits, labels, reduction="none")

    @torch.no_grad()
    def is_attack_success(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        assert labels is not None
        preds = self.model(images).argmax(dim=1)
        return preds != labels


class YOLODetectorAdapter(VictimModelAdapter):
    """Bọc mô hình YOLOv8, YOLOv5u (Ultralytics v8+) và YOLOv5 cổ điển (anchor-based).

    Tham số `yolo_format`:
      - "yolov8" hoặc "yolov5u": đầu ra raw (B, 4 + C, N), không có cột objectness.
      - "yolov5": đầu ra raw (B, N, 5 + C), có cột objectness ở vị trí 4.
    """

    def __init__(
        self,
        raw_yolo_model: nn.Module,
        conf_thresh: float = 0.25,
        topk_anchors: int = 15,
        yolo_format: str = "yolov8",
        outputs_are_probs: Optional[bool] = None,
        input_size: Optional[Tuple[int, int]] = None,
        target_logit: Optional[float] = -1.35,
        eps: float = 1e-6,
    ) -> None:
        if yolo_format not in ("yolov8", "yolov5u", "yolov5"):
            raise ValueError(
                f"yolo_format không hợp lệ: {yolo_format}. Hỗ trợ: yolov8, yolov5u, yolov5."
            )
        self.model = raw_yolo_model
        _freeze_module(self.model)
        self.conf_thresh = conf_thresh
        self.topk_anchors = topk_anchors
        self.yolo_format = yolo_format
        self.outputs_are_probs = outputs_are_probs
        self.input_size = input_size
        if target_logit is None:
            p = max(0.05, conf_thresh - 0.05)
            self.target_logit = math.log(p / (1.0 - p))
        else:
            self.target_logit = target_logit
        self.eps = eps

    def _prepare_input(self, images: torch.Tensor) -> torch.Tensor:
        if self.input_size is not None and tuple(images.shape[-2:]) != tuple(self.input_size):
            return F.interpolate(
                images, size=self.input_size, mode="bilinear", align_corners=False
            )
        return images

    def _forward_raw(self, images: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        x = self._prepare_input(images)
        raw_out = self.model(x)
        if isinstance(raw_out, (tuple, list)):
            raw_out = raw_out[0]
        return raw_out, (x.shape[-2], x.shape[-1])

    def _decode_probs(
        self, raw_out: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Trả về (boxes_cxcywh: (B, N, 4), cls_probs: (B, N, C)) trong miền xác suất [0, 1]."""
        if self.yolo_format in ("yolov8", "yolov5u"):
            boxes = raw_out[:, :4, :].transpose(1, 2)  # (B, N, 4)
            cls_raw = raw_out[:, 4:, :].transpose(1, 2)  # (B, N, C)
            is_prob = (
                self.outputs_are_probs
                if self.outputs_are_probs is not None
                else _is_prob_tensor(cls_raw)
            )
            cls_probs = cls_raw.clamp(0.0, 1.0) if is_prob else torch.sigmoid(cls_raw)
            return boxes, cls_probs

        # Classic YOLOv5: (B, N, 5 + C)
        boxes = raw_out[..., :4]
        score_raw = raw_out[..., 4:]
        is_prob = (
            self.outputs_are_probs
            if self.outputs_are_probs is not None
            else _is_prob_tensor(score_raw)
        )
        if is_prob:
            obj_prob = raw_out[..., 4].clamp(0.0, 1.0)
            cls_only = raw_out[..., 5:].clamp(0.0, 1.0)
        else:
            obj_prob = torch.sigmoid(raw_out[..., 4])
            cls_only = torch.sigmoid(raw_out[..., 5:])
        cls_probs = obj_prob.unsqueeze(-1) * cls_only  # (B, N, C)
        return boxes, cls_probs

    def _extract_class_scores(self, images: torch.Tensor) -> torch.Tensor:
        raw_out, _ = self._forward_raw(images)
        _, cls_probs = self._decode_probs(raw_out)
        max_scores, _ = cls_probs.max(dim=-1)  # (B, N)
        return max_scores

    def _extract_class_logits(self, images: torch.Tensor) -> torch.Tensor:
        max_scores = self._extract_class_scores(images)
        safe_scores = max_scores.clamp(min=self.eps, max=1.0 - self.eps)
        return torch.logit(safe_scores)

    def attack_loss(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        logits = self._extract_class_logits(images)  # (B, N)
        return _suppression_loss_from_logits(logits, target_logit=self.target_logit)

    @torch.no_grad()
    def is_attack_success(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        scores = self._extract_class_scores(images)
        max_conf_per_image, _ = scores.max(dim=1)
        return max_conf_per_image < self.conf_thresh

    @torch.no_grad()
    def predict_detections(
        self,
        images: torch.Tensor,
        conf_thresh: Optional[float] = None,
        iou_thresh: float = 0.45,
        max_det: int = 100,
    ) -> List[Dict[str, torch.Tensor]]:
        thresh = self.conf_thresh if conf_thresh is None else conf_thresh
        raw_out, (in_h, in_w) = self._forward_raw(images)
        boxes_cxcywh, cls_probs = self._decode_probs(raw_out)
        max_scores, pred_labels = cls_probs.max(dim=-1)  # (B, N)

        results: List[Dict[str, torch.Tensor]] = []
        bsz = images.shape[0]
        for b in range(bsz):
            keep_mask = max_scores[b] >= thresh
            if not keep_mask.any():
                results.append(
                    {
                        "boxes": torch.zeros((0, 4), device=images.device),
                        "scores": torch.zeros((0,), device=images.device),
                        "labels": torch.zeros((0,), dtype=torch.long, device=images.device),
                    }
                )
                continue

            b_boxes = _cxcywh_to_xyxy(boxes_cxcywh[b][keep_mask])
            b_scores = max_scores[b][keep_mask]
            b_labels = pred_labels[b][keep_mask]

            # Chuẩn hóa về [0, 1] nếu đầu ra đang ở tọa độ pixel
            if b_boxes.max().item() > 1.5:
                scale = torch.tensor(
                    [in_w, in_h, in_w, in_h], device=b_boxes.device, dtype=b_boxes.dtype
                )
                b_boxes = b_boxes / scale
            b_boxes = b_boxes.clamp(0.0, 1.0)

            # Class-aware NMS bằng cách dịch khung theo nhãn lớp
            offsets = b_labels.to(b_boxes.dtype).unsqueeze(-1) * 2.0
            keep = _nms_boxes(b_boxes + offsets, b_scores, iou_thresh)[:max_det]
            results.append(
                {
                    "boxes": b_boxes[keep],
                    "scores": b_scores[keep],
                    "labels": b_labels[keep],
                }
            )
        return results


class RTDETRDetectorAdapter(VictimModelAdapter):
    """Bọc mô hình RT-DETR (Ultralytics RTDETR `model.model` hoặc DETR/HuggingFace).

    Hỗ trợ hai dạng đầu ra phổ biến:
      - Ultralytics eval(): tensor/tuple (B, Q, 4 + C) với 4 cột đầu là cxcywh chuẩn hóa.
      - HuggingFace / DETR: dict hoặc object chứa `logits`/`pred_logits` (B, Q, C) và `pred_boxes` (B, Q, 4).
    """

    def __init__(
        self,
        raw_rtdetr_model: nn.Module,
        conf_thresh: float = 0.25,
        outputs_are_probs: Optional[bool] = None,
        input_size: Optional[Tuple[int, int]] = (640, 640),
        target_logit: Optional[float] = -1.35,
        eps: float = 1e-6,
    ) -> None:
        self.model = raw_rtdetr_model
        _freeze_module(self.model)
        self.conf_thresh = conf_thresh
        self.outputs_are_probs = outputs_are_probs
        self.input_size = input_size
        if target_logit is None:
            p = max(0.05, conf_thresh - 0.05)
            self.target_logit = math.log(p / (1.0 - p))
        else:
            self.target_logit = target_logit
        self.eps = eps

    def _prepare_input(self, images: torch.Tensor) -> torch.Tensor:
        if self.input_size is not None and tuple(images.shape[-2:]) != tuple(self.input_size):
            return F.interpolate(
                images, size=self.input_size, mode="bilinear", align_corners=False
            )
        return images

    def _forward_queries(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]:
        """Trả về (boxes_cxcywh: (B, Q, 4), cls_logits: (B, Q, C), cls_probs: (B, Q, C), (in_h, in_w))."""
        x = self._prepare_input(images)
        raw_out = self.model(x)
        forced_logits = False

        if isinstance(raw_out, dict):
            cls_raw = raw_out.get("logits", raw_out.get("pred_logits"))
            boxes = raw_out["pred_boxes"]
        elif hasattr(raw_out, "logits") and hasattr(raw_out, "pred_boxes"):
            cls_raw = raw_out.logits
            boxes = raw_out.pred_boxes
        elif (
            isinstance(raw_out, (tuple, list))
            and len(raw_out) >= 2
            and isinstance(raw_out[1], (tuple, list))
            and len(raw_out[1]) >= 2
            and isinstance(raw_out[1][0], torch.Tensor)
            and isinstance(raw_out[1][1], torch.Tensor)
            and raw_out[1][0].shape[-1] == 4
        ):
            # Ultralytics RT-DETR (8.3 & 8.4): raw_out[1] = (dec_bboxes, dec_scores, ...)
            # dec_bboxes: (L, B, Q, 4) normalized cxcywh; dec_scores: (L, B, Q, nc) pre-sigmoid logits
            dec_bboxes, dec_scores = raw_out[1][0], raw_out[1][1]
            boxes = dec_bboxes[-1] if dec_bboxes.ndim == 4 else dec_bboxes
            cls_raw = dec_scores[-1] if dec_scores.ndim == 4 else dec_scores
            forced_logits = True
        else:
            if isinstance(raw_out, (tuple, list)):
                raw_out = raw_out[0]
            boxes = raw_out[..., :4]
            cls_raw = raw_out[..., 4:]

        is_prob = (
            False
            if forced_logits
            else (
                self.outputs_are_probs
                if self.outputs_are_probs is not None
                else _is_prob_tensor(cls_raw)
            )
        )
        if is_prob:
            cls_probs = cls_raw.clamp(min=self.eps, max=1.0 - self.eps)
            cls_logits = torch.logit(cls_probs)
        else:
            cls_logits = cls_raw
            cls_probs = torch.sigmoid(cls_raw)

        return boxes, cls_logits, cls_probs, (x.shape[-2], x.shape[-1])

    def attack_loss(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        _, cls_logits, _, _ = self._forward_queries(images)
        max_logits, _ = cls_logits.max(dim=-1)  # (B, Q)
        return _suppression_loss_from_logits(max_logits, target_logit=self.target_logit)

    @torch.no_grad()
    def is_attack_success(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        _, _, cls_probs, _ = self._forward_queries(images)
        max_scores = cls_probs.max(dim=-1).values.max(dim=-1).values  # (B,)
        return max_scores < self.conf_thresh

    @torch.no_grad()
    def predict_detections(
        self,
        images: torch.Tensor,
        conf_thresh: Optional[float] = None,
        iou_thresh: float = 0.45,
        max_det: int = 100,
    ) -> List[Dict[str, torch.Tensor]]:
        thresh = self.conf_thresh if conf_thresh is None else conf_thresh
        boxes_cxcywh, _, cls_probs, (in_h, in_w) = self._forward_queries(images)
        max_scores, pred_labels = cls_probs.max(dim=-1)  # (B, Q)

        results: List[Dict[str, torch.Tensor]] = []
        for b in range(images.shape[0]):
            keep_mask = max_scores[b] >= thresh
            if not keep_mask.any():
                results.append(
                    {
                        "boxes": torch.zeros((0, 4), device=images.device),
                        "scores": torch.zeros((0,), device=images.device),
                        "labels": torch.zeros((0,), dtype=torch.long, device=images.device),
                    }
                )
                continue

            b_boxes = _cxcywh_to_xyxy(boxes_cxcywh[b][keep_mask])
            b_scores = max_scores[b][keep_mask]
            b_labels = pred_labels[b][keep_mask]

            if b_boxes.max().item() > 1.5:
                scale = torch.tensor(
                    [in_w, in_h, in_w, in_h], device=b_boxes.device, dtype=b_boxes.dtype
                )
                b_boxes = b_boxes / scale
            b_boxes = b_boxes.clamp(0.0, 1.0)

            order = b_scores.argsort(descending=True)[:max_det]
            results.append(
                {
                    "boxes": b_boxes[order],
                    "scores": b_scores[order],
                    "labels": b_labels[order],
                }
            )
        return results


class FasterRCNNDetectorAdapter(VictimModelAdapter):
    """Bọc mô hình Faster R-CNN (Torchvision) với lan truyền gradient trước bước NMS.

    Trong Torchvision, lớp 0 là nền (background) và các lớp vật cấm nằm ở chỉ số 1..C.
    Hàm `attack_loss` đi qua `transform -> backbone -> rpn -> roi_heads` để lấy trực tiếp
    `class_logits` của mọi RPN proposal và tính logit(P_fg) = logsumexp(z_1:C) - z_0,
    giúp gradient chảy mượt mà không bị bão hòa và tránh đổi nhãn qua lại giữa các lớp dao kéo.
    """

    def __init__(
        self,
        frcnn_model: nn.Module,
        conf_thresh: float = 0.25,
        target_logit: Optional[float] = -1.35,
        rpn_weight: float = 0.0,
        rpn_target_logit: float = -1.0,
    ) -> None:
        self.model = frcnn_model
        _freeze_module(self.model)
        self.conf_thresh = conf_thresh
        if target_logit is None:
            p = max(0.05, conf_thresh - 0.05)
            self.target_logit = math.log(p / (1.0 - p))
        else:
            self.target_logit = target_logit
        self.rpn_weight = rpn_weight
        self.rpn_target_logit = rpn_target_logit

    def attack_loss(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        bsz = images.shape[0]
        img_list = [images[b] for b in range(bsz)]

        # 1. Tiền xử lý khả vi (chuẩn hóa + nội suy kích thước) và trích xuất đặc trưng FPN
        image_list, _ = self.model.transform(img_list, None)
        features = self.model.backbone(image_list.tensors)
        if isinstance(features, torch.Tensor):
            features = OrderedDict([("0", features)])

        # 2. Sinh RPN proposals (tọa độ đề xuất ở chế độ eval)
        proposals, _ = self.model.rpn(image_list, features, None)

        # 3. Trích xuất đặc trưng RoI và tính class_logits TRƯỚC bước NMS / lọc ngưỡng
        box_features = self.model.roi_heads.box_roi_pool(
            features, proposals, image_list.image_sizes
        )
        box_features = self.model.roi_heads.box_head(box_features)
        class_logits, _ = self.model.roi_heads.box_predictor(box_features)

        counts = [int(p.shape[0]) for p in proposals]
        split_logits = torch.split(class_logits, counts, dim=0)

        rpn_obj_levels: Optional[List[torch.Tensor]] = None
        if self.rpn_weight > 0.0:
            rpn_obj_levels, _ = self.model.rpn.head(list(features.values()))

        losses: List[torch.Tensor] = []
        for b, logits_b in enumerate(split_logits):
            if logits_b.numel() == 0:
                loss_b = images[b].sum() * 0.0
            else:
                # logit(P_fg) = log(sum_{c=1..C} exp(z_c)) - z_0
                fg_vs_bg_logit = torch.logsumexp(logits_b[:, 1:], dim=-1) - logits_b[:, 0]
                loss_b = _suppression_loss_from_logits(
                    fg_vs_bg_logit, target_logit=self.target_logit
                )

            if self.rpn_weight > 0.0 and rpn_obj_levels is not None:
                rpn_logits_b = torch.cat(
                    [lvl[b].reshape(-1) for lvl in rpn_obj_levels], dim=0
                )
                rpn_loss_b = _suppression_loss_from_logits(
                    rpn_logits_b, target_logit=self.rpn_target_logit
                )
                loss_b = loss_b + self.rpn_weight * rpn_loss_b

            losses.append(loss_b)

        return torch.stack(losses, dim=0)

    @torch.no_grad()
    def predict_detections(
        self,
        images: torch.Tensor,
        conf_thresh: Optional[float] = None,
        iou_thresh: float = 0.45,
        max_det: int = 100,
    ) -> List[Dict[str, torch.Tensor]]:
        thresh = self.conf_thresh if conf_thresh is None else conf_thresh
        bsz, _, height, width = images.shape
        img_list = [images[b] for b in range(bsz)]
        outputs = self.model(img_list)

        scale = torch.tensor(
            [width, height, width, height], device=images.device, dtype=images.dtype
        )
        results: List[Dict[str, torch.Tensor]] = []
        for out in outputs:
            scores = out["scores"]
            keep = scores >= thresh
            if not keep.any():
                results.append(
                    {
                        "boxes": torch.zeros((0, 4), device=images.device),
                        "scores": torch.zeros((0,), device=images.device),
                        "labels": torch.zeros((0,), dtype=torch.long, device=images.device),
                    }
                )
                continue

            boxes = (out["boxes"][keep] / scale).clamp(0.0, 1.0)[:max_det]
            # Quy đổi nhãn Torchvision (1..C) về hệ 0..C-1 đồng nhất với YOLO/OPIXray
            labels = (out["labels"][keep] - 1).clamp(min=0)[:max_det]
            results.append(
                {
                    "boxes": boxes,
                    "scores": scores[keep][:max_det],
                    "labels": labels,
                }
            )
        return results

    @torch.no_grad()
    def is_attack_success(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        dets = self.predict_detections(images, conf_thresh=0.0)
        flags: List[bool] = []
        for d in dets:
            if d["scores"].numel() == 0:
                flags.append(True)
            else:
                flags.append(float(d["scores"].max().item()) < self.conf_thresh)
        return torch.tensor(flags, dtype=torch.bool, device=images.device)


class EnsembleDetectorAdapter(VictimModelAdapter):
    """Kết hợp nhiều detector nguồn để chạy tấn công tập hợp (Ensemble Attack)."""

    def __init__(
        self,
        adapters: Sequence[VictimModelAdapter],
        weights: Optional[Sequence[float]] = None,
        require_all_success: bool = True,
    ) -> None:
        if len(adapters) == 0:
            raise ValueError("EnsembleDetectorAdapter cần ít nhất 1 adapter.")
        self.adapters = list(adapters)
        if weights is None:
            w = [1.0 / len(self.adapters)] * len(self.adapters)
        else:
            total = sum(weights)
            w = [float(x) / total for x in weights]
        self.weights = w
        self.require_all_success = require_all_success

    def attack_loss(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        total_loss: Optional[torch.Tensor] = None
        for adapter, weight in zip(self.adapters, self.weights):
            cur = weight * adapter.attack_loss(images, labels=labels, gt_boxes=gt_boxes)
            total_loss = cur if total_loss is None else total_loss + cur
        assert total_loss is not None
        return total_loss

    @torch.no_grad()
    def is_attack_success(
        self,
        images: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        gt_boxes: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        masks = [
            adapter.is_attack_success(images, labels=labels, gt_boxes=gt_boxes)
            for adapter in self.adapters
        ]
        stacked = torch.stack(masks, dim=0)
        return stacked.all(dim=0) if self.require_all_success else stacked.any(dim=0)