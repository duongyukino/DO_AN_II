from typing import Dict, Tuple
import numpy as np
import torch
from scipy.ndimage import (
    binary_closing,
    binary_erosion,
    binary_fill_holes,
    distance_transform_edt,
    label as cc_label,
)


def _disk_structure(radius: int) -> np.ndarray:
    if radius <= 0:
        return np.ones((1, 1), dtype=bool)
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (x * x + y * y) <= (radius * radius)


@torch.no_grad()
def extract_baggage_region(
    images: torch.Tensor,
    white_thresh: float = 0.95,
    erode_px: int = 8,
    min_comp_ratio: float = 0.005,
) -> Dict[str, torch.Tensor]:
    """
    Tách vùng hành lý soi chiếu X-quang (loại bỏ nền trắng) cho cả batch ảnh (B, 3, H, W).
    Trả về:
      - raw_mask:    (B, H, W) float {0, 1} mặt nạ hành lý đầy đủ (dùng đo % tràn nền trắng)
      - safe_mask:   (B, H, W) float {0, 1} mặt nạ hành lý đã co biên vào trong erode_px (dùng phạt & chiếu tâm)
      - dist_out:    (B, H, W) float >=0 khoảng cách chuẩn hóa ra ngoài safe_mask (0 bên trong)
      - nearest_yx:  (B, 2, H, W) long tọa độ (y, x) gần nhất nằm trong safe_mask
      - bboxes:      (B, 4) float [x1, y1, x2, y2] chuẩn hóa [0, 1] của vùng hành lý
    """
    device = images.device
    bsz, _, height, width = images.shape
    min_ch = images.detach().cpu().min(dim=1).values.numpy()  # (B, H, W)
    close_struct = _disk_structure(3)

    raw_list, safe_list, dist_list, near_list, bbox_list = [], [], [], [], []
    scale_norm = float(max(height, width))
    min_pixels = int(height * width * min_comp_ratio)

    for b in range(bsz):
        fg = min_ch[b] < white_thresh
        fg = binary_closing(fg, structure=close_struct)
        fg = binary_fill_holes(fg)

        # Lọc bỏ các chấm nhiễu bụi rất nhỏ ngoài nền trắng, giữ lại toàn bộ các kiện hành lý
        labeled, n_comp = cc_label(fg)
        if n_comp > 0:
            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            keep_ids = np.where(counts >= min_pixels)[0]
            if len(keep_ids) == 0:
                keep_ids = np.array([int(np.argmax(counts))])
            fg = np.isin(labeled, keep_ids)

        # Nếu ảnh tối toàn khung hoặc tách rỗng, fallback an toàn
        if fg.sum() < max(64, int(0.01 * height * width)):
            fg = np.ones((height, width), dtype=bool)

        # Co biên khỏi mép nền trắng (border_value=1 để không ăn mòn vô ích cạnh ảnh nếu túi chạm biên)
        safe = fg.copy()
        for r_try in (erode_px, max(2, erode_px // 2), 0):
            if r_try == 0:
                safe = fg.copy()
                break
            cand = binary_erosion(fg, structure=_disk_structure(r_try), border_value=1)
            if cand.sum() >= max(64, int(0.015 * height * width)):
                safe = cand
                break

        dist_px, nearest = distance_transform_edt(~safe, return_indices=True)
        dist_norm = (dist_px / scale_norm).astype(np.float32)

        ys, xs = np.where(fg)
        bbox = np.array(
            [xs.min() / width, ys.min() / height, xs.max() / width, ys.max() / height],
            dtype=np.float32,
        )

        raw_list.append(fg.astype(np.float32))
        safe_list.append(safe.astype(np.float32))
        dist_list.append(dist_norm)
        near_list.append(nearest.astype(np.int64))
        bbox_list.append(bbox)

    return {
        "raw_mask": torch.from_numpy(np.stack(raw_list, axis=0)).to(device),
        "safe_mask": torch.from_numpy(np.stack(safe_list, axis=0)).to(device),
        "dist_out": torch.from_numpy(np.stack(dist_list, axis=0)).to(device),
        "nearest_yx": torch.from_numpy(np.stack(near_list, axis=0)).to(device),
        "bboxes": torch.from_numpy(np.stack(bbox_list, axis=0)).to(device),
    }


def baggage_outside_penalty_loss(
    masks: torch.Tensor,
    safe_mask: torch.Tensor,
    dist_out: torch.Tensor,
    dist_gain: float = 8.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Hàm phạt khả vi ép 100% pixel của vật cản nằm trong vùng hành lý an toàn (safe_mask).
    reduction="mean" trả về scalar; reduction="none" trả về vector (B,) cho từng ảnh.
    """
    if masks.ndim == 4:
        obj_masks = masks.clamp(min=0.0, max=1.0).sum(dim=1).clamp(max=1.0)  # (B, H, W)
    elif masks.ndim == 3:
        obj_masks = masks.clamp(min=0.0, max=1.0)
    else:
        raise ValueError(f"masks phải có 3 hoặc 4 chiều, nhận {tuple(masks.shape)}")

    outside_weight = (1.0 - safe_mask) + dist_gain * dist_out
    num = (obj_masks * outside_weight).sum(dim=(1, 2))
    denom = obj_masks.sum(dim=(1, 2)).clamp(min=1.0)
    per_sample = num / denom
    if reduction == "none":
        return per_sample
    return per_sample.mean()


@torch.no_grad()
def project_centers_into_baggage_(
    centers: torch.Tensor,
    safe_mask: torch.Tensor,
    nearest_yx: torch.Tensor,
) -> None:
    """
    Chiếu trực tiếp (in-place) các tâm vật cản (B, K, 2) chuẩn hóa [x, y] về điểm gần nhất
    nằm bên trong safe_mask nếu tâm đó bị trôi ra nền trắng.
    """
    bsz, n_obj, _ = centers.shape
    height, width = safe_mask.shape[1], safe_mask.shape[2]
    for b in range(bsz):
        for k in range(n_obj):
            cx = float(centers[b, k, 0].clamp(0.0, 1.0).item())
            cy = float(centers[b, k, 1].clamp(0.0, 1.0).item())
            ix = min(max(int(round(cx * (width - 1))), 0), width - 1)
            iy = min(max(int(round(cy * (height - 1))), 0), height - 1)
            if safe_mask[b, iy, ix].item() < 0.5:
                ny = int(nearest_yx[b, 0, iy, ix].item())
                nx = int(nearest_yx[b, 1, iy, ix].item())
                centers[b, k, 0] = (nx + 0.5) / width
                centers[b, k, 1] = (ny + 0.5) / height


@torch.no_grad()
def compute_white_bg_bleed_ratio(
    masks: torch.Tensor,
    raw_mask: torch.Tensor,
    mask_thresh: float = 0.05,
) -> torch.Tensor:
    """Đo tỷ lệ phần trăm pixel vật cản (m > mask_thresh) bị tràn ra nền trắng cho từng ảnh (B,)."""
    if masks.ndim == 4:
        union_m = masks.clamp(min=0.0, max=1.0).sum(dim=1).clamp(max=1.0)
    else:
        union_m = masks.clamp(min=0.0, max=1.0)
    active = (union_m > mask_thresh).float()
    outside = active * (1.0 - raw_mask)
    return 100.0 * outside.sum(dim=(1, 2)) / active.sum(dim=(1, 2)).clamp(min=1.0)
