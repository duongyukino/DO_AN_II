from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from phys_adv.renderer import ParametricObjectBatch

# 7 nhóm vật liệu độc lập khớp trực tiếp với tâm cụm trong data/processed/palettes/palette_128.npy
DEFAULT_XRAY_MATERIALS: Dict[str, Tuple[float, float, float]] = {
    "opaque_heavy_metal": (0.0112, 0.0294, 0.0146),  # Kim loại rất dày / đen đặc (baseline cũ)
    "iron_heavy_metal": (0.0562, 0.2381, 0.7333),    # Sắt, thép tiêu chuẩn (xanh dương đậm)
    "ceramic_zirconia": (0.1702, 0.3814, 0.6140),    # Gốm mật độ cao (xanh lam-lục)
    "aluminum_alloy": (0.2410, 0.4669, 0.3374),      # Hợp kim nhôm (xanh lục đậm)
    "gfrp_glass": (0.2987, 0.5939, 0.4821),          # Composite GFRP / thủy tinh dày (xanh lục vừa)
    "cfrp_composite": (0.6165, 0.5249, 0.3506),      # Composite CFRP (trung gian cam-lục)
    "organic_plastic": (0.8674, 0.5121, 0.1780),     # Nhựa hữu cơ (cam)
}


def rgb_to_beer_lambert_mu(
    rgb: torch.Tensor,
    reference_depth: float = 1.0,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Quy đổi màu truyền qua RGB trong [0, 1] sang hệ số suy giảm Beer-Lambert mu = -ln(rgb) / d_ref."""
    safe_rgb = torch.clamp(rgb.float(), min=eps, max=0.995)
    return -torch.log(safe_rgb) / max(float(reference_depth), 1e-6)


def load_opixray_palette(
    palette_dir: str | Path = "data/processed/palettes",
    material_type: str = "iron_heavy_metal",
    device: Optional[torch.device] = None,
    palette_file: Optional[str] = "palette_128.npy",
    exclude_background: bool = True,
    bg_luminance_thresh: float = 0.92,
    max_color_dist: Optional[float] = 0.35,
    legacy_luminance_sort: bool = False,
) -> torch.Tensor:
    """Nạp bảng màu K-means từ OPIXray và khớp cụm gần nhất theo màu chuẩn X-quang."""
    mat_key = (material_type or "iron_heavy_metal").lower()
    if not legacy_luminance_sort and mat_key not in DEFAULT_XRAY_MATERIALS:
        raise ValueError(
            f"Vật liệu không hợp lệ: {material_type}. "
            f"Các khóa hợp lệ: {list(DEFAULT_XRAY_MATERIALS.keys())}"
        )

    ref_tuple = DEFAULT_XRAY_MATERIALS.get(
        mat_key, DEFAULT_XRAY_MATERIALS["iron_heavy_metal"]
    )
    ref_color = torch.tensor(ref_tuple, dtype=torch.float32)

    palette_path = Path(palette_dir)
    colors: Optional[torch.Tensor] = None

    if palette_path.exists():
        target_file: Optional[Path] = None
        if palette_path.is_file():
            target_file = palette_path
        elif palette_file is not None and (palette_path / palette_file).is_file():
            target_file = palette_path / palette_file
        else:
            for ext in ("*.npy", "*.pt", "*.json"):
                matches = sorted(palette_path.glob(ext))
                if matches:
                    target_file = matches[0]
                    break

        if target_file is not None:
            suffix = target_file.suffix.lower()
            if suffix == ".npy":
                arr = np.load(target_file)
                colors = torch.tensor(arr, dtype=torch.float32)
            elif suffix == ".pt":
                try:
                    loaded = torch.load(target_file, map_location="cpu", weights_only=False)
                except TypeError:
                    loaded = torch.load(target_file, map_location="cpu")
                if isinstance(loaded, dict) and "centers" in loaded:
                    colors = torch.tensor(loaded["centers"], dtype=torch.float32)
                elif torch.is_tensor(loaded):
                    colors = loaded.float()
            elif suffix == ".json":
                with open(target_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    colors = torch.tensor(data, dtype=torch.float32)

    if colors is not None and colors.ndim == 2 and colors.shape[-1] == 3 and colors.shape[0] > 0:
        if colors.max() > 1.0:
            colors = colors / 255.0
        colors = torch.clamp(colors, min=0.0, max=1.0)

        if legacy_luminance_sort:
            luminance = colors.mean(dim=-1)
            order = torch.argsort(luminance)
            if "iron" in mat_key or "heavy" in mat_key or "metal" in mat_key:
                idx = order[0]
            elif "alum" in mat_key or "alloy" in mat_key or "medium" in mat_key:
                idx = order[len(order) // 2]
            elif "organ" in mat_key or "plastic" in mat_key or "light" in mat_key:
                idx = order[-1]
            else:
                idx = order[0]
            chosen = colors[idx]
            return chosen.to(device) if device is not None else chosen

        valid_colors = colors
        if exclude_background:
            fg_mask = colors.mean(dim=-1) < bg_luminance_thresh
            if fg_mask.any():
                valid_colors = colors[fg_mask]

        dists = torch.linalg.norm(valid_colors - ref_color[None, :], dim=-1)
        min_dist, best_idx = torch.min(dists, dim=0)
        if max_color_dist is None or float(min_dist.item()) <= max_color_dist:
            chosen = valid_colors[best_idx]
            return chosen.to(device) if device is not None else chosen

    return ref_color.to(device) if device is not None else ref_color


def build_mu_rgb_batch(
    batch_size: int,
    material_types: str | Sequence[str] = "iron_heavy_metal",
    num_objects: int = 1,
    palette_dir: str | Path = "data/processed/palettes",
    reference_depth: float = 1.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Tạo tensor hệ số suy giảm mu_rgb kích thước (B, M, 3) từ 1 vật liệu hoặc danh sách vật liệu."""
    if isinstance(material_types, str):
        mats = [material_types] * num_objects
    else:
        mats = list(material_types)
        if len(mats) == 0:
            raise ValueError("material_types không được rỗng.")
        if len(mats) < num_objects:
            mats = [mats[i % len(mats)] for i in range(num_objects)]
        else:
            mats = mats[:num_objects]

    mus: List[torch.Tensor] = []
    for mat in mats:
        rgb = load_opixray_palette(
            palette_dir=palette_dir,
            material_type=mat,
            device=device,
        )
        mus.append(rgb_to_beer_lambert_mu(rgb, reference_depth=reference_depth))

    mu_stack = torch.stack(mus, dim=0)  # (M, 3)
    return mu_stack.unsqueeze(0).repeat(batch_size, 1, 1)  # (B, M, 3)


@dataclass
class ShapeConstraintConfig:
    """Cấu hình miền khả thi vật lý và hình học cho từng loại hình dạng."""

    shape_type: str = "stick"
    l_min: float = 0.08
    l_max: float = 0.24
    w_min: float = 0.012
    w_max: float = 0.035
    aspect_min: float = 3.0
    aspect_max: float = 18.0
    depth_min: float = 0.35
    depth_max: float = 1.60
    margin: float = 0.02
    target_gap: float = 0.012
    max_area: Optional[float] = None
    area_fill_factor: float = 1.0
    shape_param_min: Optional[float] = None
    shape_param_max: Optional[float] = None
    default_shape_param: float = 0.25

    @classmethod
    def preset_stick(cls, max_area: Optional[float] = None) -> "ShapeConstraintConfig":
        return cls(
            shape_type="stick",
            l_min=0.08,
            l_max=0.24,
            w_min=0.012,
            w_max=0.035,
            aspect_min=3.0,
            aspect_max=18.0,
            max_area=max_area,
            area_fill_factor=1.0,
        )

    @classmethod
    def preset_box(cls, max_area: Optional[float] = None) -> "ShapeConstraintConfig":
        return cls(
            shape_type="box",
            l_min=0.05,
            l_max=0.16,
            w_min=0.04,
            w_max=0.14,
            aspect_min=1.0,
            aspect_max=3.5,
            max_area=max_area,
            area_fill_factor=1.0,
        )

    @classmethod
    def preset_capsule(cls, max_area: Optional[float] = None) -> "ShapeConstraintConfig":
        return cls(
            shape_type="capsule",
            l_min=0.07,
            l_max=0.22,
            w_min=0.015,
            w_max=0.045,
            aspect_min=2.0,
            aspect_max=12.0,
            max_area=max_area,
            area_fill_factor=0.88,
        )

    @classmethod
    def preset_hollow_box(cls, max_area: Optional[float] = None) -> "ShapeConstraintConfig":
        return cls(
            shape_type="hollow_box",
            l_min=0.06,
            l_max=0.18,
            w_min=0.05,
            w_max=0.16,
            aspect_min=1.0,
            aspect_max=3.0,
            max_area=max_area,
            area_fill_factor=0.60,
            shape_param_min=0.12,
            shape_param_max=0.42,
            default_shape_param=0.25,
        )

    @classmethod
    def preset_ring(cls, max_area: Optional[float] = None) -> "ShapeConstraintConfig":
        return cls(
            shape_type="ring",
            l_min=0.06,
            l_max=0.17,
            w_min=0.06,
            w_max=0.17,
            aspect_min=1.0,
            aspect_max=1.35,
            max_area=max_area,
            area_fill_factor=0.55,
            shape_param_min=0.14,
            shape_param_max=0.45,
            default_shape_param=0.28,
        )

    @classmethod
    def preset_l_shape(cls, max_area: Optional[float] = None) -> "ShapeConstraintConfig":
        return cls(
            shape_type="l_shape",
            l_min=0.07,
            l_max=0.20,
            w_min=0.06,
            w_max=0.18,
            aspect_min=1.0,
            aspect_max=2.5,
            max_area=max_area,
            area_fill_factor=0.55,
            shape_param_min=0.15,
            shape_param_max=0.45,
            default_shape_param=0.28,
        )

    @classmethod
    def preset_bezier_wire(cls, max_area: Optional[float] = None) -> "ShapeConstraintConfig":
        return cls(
            shape_type="bezier_wire",
            l_min=0.09,
            l_max=0.26,
            w_min=0.010,
            w_max=0.030,
            aspect_min=3.5,
            aspect_max=22.0,
            max_area=max_area,
            area_fill_factor=1.15,
            shape_param_min=-0.65,
            shape_param_max=0.65,
            default_shape_param=0.28,
        )

    @classmethod
    def from_shape_name(
        cls,
        shape_type: str,
        max_area: Optional[float] = None,
    ) -> "ShapeConstraintConfig":
        key = (shape_type or "stick").lower()
        presets = {
            "stick": cls.preset_stick,
            "box": cls.preset_box,
            "capsule": cls.preset_capsule,
            "hollow_box": cls.preset_hollow_box,
            "ring": cls.preset_ring,
            "l_shape": cls.preset_l_shape,
            "bezier_wire": cls.preset_bezier_wire,
        }
        if key not in presets:
            raise ValueError(
                f"Hình dạng không hợp lệ: {shape_type}. Hỗ trợ: {list(presets.keys())}"
            )
        return presets[key](max_area=max_area)


class PhysicalConstraintProjector:
    """Bộ chiếu nghiệm (Projection) và hàm phạt ràng buộc hình học / vật lý."""

    def __init__(self, config: ShapeConstraintConfig) -> None:
        self.config = config

    @staticmethod
    def compute_aabb_half_extents(
        sizes: torch.Tensor,
        angles: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tính nửa chiều rộng (hx) và nửa chiều cao (hy) của khung bao AABB khi xoay góc theta."""
        hl = 0.5 * sizes[..., 0]
        hw = 0.5 * sizes[..., 1]
        cos_a = torch.abs(torch.cos(angles))
        sin_a = torch.abs(torch.sin(angles))
        hx = hl * cos_a + hw * sin_a
        hy = hl * sin_a + hw * cos_a
        return hx, hy

    @torch.no_grad()
    def project_shape_and_material(self, params: ParametricObjectBatch) -> None:
        cfg = self.config
        l = params.sizes[..., 0].clamp(min=cfg.l_min, max=cfg.l_max)
        w = params.sizes[..., 1].clamp(min=cfg.w_min, max=cfg.w_max)

        # Đảm bảo tỷ lệ dài/rộng nằm trong [aspect_min, aspect_max]
        w_max_by_aspect = (l / max(cfg.aspect_min, 1e-6)).clamp(min=cfg.w_min, max=cfg.w_max)
        w_min_by_aspect = (l / max(cfg.aspect_max, 1e-6)).clamp(min=cfg.w_min, max=cfg.w_max)
        w = torch.minimum(torch.maximum(w, w_min_by_aspect), w_max_by_aspect)

        # Áp dụng ngân sách diện tích max_area (nếu bật) để so sánh công bằng giữa 7 hình dạng
        if cfg.max_area is not None and cfg.max_area > 0.0:
            eff_area = l * w * max(cfg.area_fill_factor, 1e-6)
            scale = torch.clamp(torch.sqrt(cfg.max_area / eff_area.clamp(min=1e-8)), max=1.0)
            l = (l * scale).clamp(min=cfg.l_min, max=cfg.l_max)
            w = (w * scale).clamp(min=cfg.w_min, max=cfg.w_max)
            # Nếu l chạm cận dưới l_min trước, co tiếp w để không vượt max_area
            max_w_area = cfg.max_area / (l * max(cfg.area_fill_factor, 1e-6)).clamp(min=1e-8)
            w = torch.minimum(w, max_w_area.clamp(min=cfg.w_min))

        params.sizes[..., 0].copy_(l)
        params.sizes[..., 1].copy_(w)

        # Chuẩn hóa góc xoay về [-pi, pi]
        wrapped_angles = torch.remainder(params.angles + math.pi, 2.0 * math.pi) - math.pi
        params.angles.copy_(wrapped_angles)

        # Chặn độ dày tương đối
        params.depths.clamp_(min=cfg.depth_min, max=cfg.depth_max)

        # Chặn tham số hình dạng phụ (wall_ratio, arm_ratio, bezier_bend)
        if (
            params.shape_params is not None
            and cfg.shape_param_min is not None
            and cfg.shape_param_max is not None
        ):
            params.shape_params.clamp_(min=cfg.shape_param_min, max=cfg.shape_param_max)

    @torch.no_grad()
    def _clamp_centers_inside_image(self, params: ParametricObjectBatch) -> None:
        hx, hy = self.compute_aabb_half_extents(params.sizes, params.angles)
        margin = self.config.margin
        min_x = (margin + hx).clamp(max=0.49)
        max_x = (1.0 - margin - hx).clamp(min=0.51)
        min_y = (margin + hy).clamp(max=0.49)
        max_y = (1.0 - margin - hy).clamp(min=0.51)

        params.centers[..., 0].copy_(torch.minimum(torch.maximum(params.centers[..., 0], min_x), max_x))
        params.centers[..., 1].copy_(torch.minimum(torch.maximum(params.centers[..., 1], min_y), max_y))

    @torch.no_grad()
    def project_non_overlapping(
        self,
        params: ParametricObjectBatch,
        gt_boxes_list: List[torch.Tensor],
    ) -> None:
        """Đẩy khung bao AABB của từng vật thể ra ngoài mọi hộp vật cấm cộng khoảng hở target_gap."""
        self._clamp_centers_inside_image(params)
        hx, hy = self.compute_aabb_half_extents(params.sizes, params.angles)
        gap = self.config.target_gap
        bsz, num_obj, _ = params.centers.shape

        for b in range(bsz):
            boxes = gt_boxes_list[b]
            if boxes is None or boxes.numel() == 0:
                continue
            boxes_b = boxes.to(params.centers.device)
            for m in range(num_obj):
                cx = float(params.centers[b, m, 0].item())
                cy = float(params.centers[b, m, 1].item())
                ehx = float(hx[b, m].item())
                ehy = float(hy[b, m].item())

                for _ in range(3):
                    moved = False
                    for k in range(boxes_b.shape[0]):
                        x1, y1, x2, y2 = [float(v.item()) for v in boxes_b[k]]
                        req_left = x1 - gap - ehx
                        req_right = x2 + gap + ehx
                        req_top = y1 - gap - ehy
                        req_bottom = y2 + gap + ehy

                        if req_left < cx < req_right and req_top < cy < req_bottom:
                            candidates = [
                                (abs(cx - req_left), req_left, cy),
                                (abs(req_right - cx), req_right, cy),
                                (abs(cy - req_top), cx, req_top),
                                (abs(req_bottom - cy), cx, req_bottom),
                            ]
                            # Ưu tiên phương đẩy ra khỏi hộp mà vẫn nằm trong biên ảnh
                            valid = [
                                c for c in candidates
                                if (self.config.margin + ehx <= c[1] <= 1.0 - self.config.margin - ehx)
                                and (self.config.margin + ehy <= c[2] <= 1.0 - self.config.margin - ehy)
                            ]
                            pool = valid if valid else candidates
                            _, cx, cy = min(pool, key=lambda item: item[0])
                            moved = True
                    if not moved:
                        break

                params.centers[b, m, 0] = cx
                params.centers[b, m, 1] = cy

        self._clamp_centers_inside_image(params)

    @torch.no_grad()
    def project(
        self,
        params: ParametricObjectBatch,
        gt_boxes_list: List[torch.Tensor],
        enforce_aabb_non_overlap: bool = True,
    ) -> None:
        self.project_shape_and_material(params)
        if enforce_aabb_non_overlap:
            self.project_non_overlapping(params, gt_boxes_list)
        else:
            self._clamp_centers_inside_image(params)

    def non_overlap_penalty_loss(
        self,
        params: ParametricObjectBatch,
        gt_boxes_list: List[torch.Tensor],
    ) -> torch.Tensor:
        """Hàm phạt khả vi khi AABB vật thể xâm lấn vào vùng gt_boxes (+ target_gap)."""
        hx, hy = self.compute_aabb_half_extents(params.sizes, params.angles)
        gap = self.config.target_gap
        bsz = params.centers.shape[0]
        device = params.centers.device

        penalties: List[torch.Tensor] = []
        for b in range(bsz):
            boxes = gt_boxes_list[b]
            if boxes is None or boxes.numel() == 0:
                penalties.append(params.centers[b].sum() * 0.0)
                continue

            boxes_b = boxes.to(device=device, dtype=params.centers.dtype)  # (K, 4)
            ox1 = params.centers[b, :, 0] - hx[b]
            oy1 = params.centers[b, :, 1] - hy[b]
            ox2 = params.centers[b, :, 0] + hx[b]
            oy2 = params.centers[b, :, 1] + hy[b]

            gx1 = boxes_b[:, 0] - gap
            gy1 = boxes_b[:, 1] - gap
            gx2 = boxes_b[:, 2] + gap
            gy2 = boxes_b[:, 3] + gap

            inter_w = torch.clamp(
                torch.minimum(ox2[:, None], gx2[None, :]) - torch.maximum(ox1[:, None], gx1[None, :]),
                min=0.0,
            )
            inter_h = torch.clamp(
                torch.minimum(oy2[:, None], gy2[None, :]) - torch.maximum(oy1[:, None], gy1[None, :]),
                min=0.0,
            )
            inter_area = inter_w * inter_h  # (M, K)
            penalties.append(inter_area.sum())

        return torch.stack(penalties, dim=0).mean()

    def mask_non_overlap_penalty_loss(
        self,
        masks: torch.Tensor,
        gt_boxes_list: List[torch.Tensor],
    ) -> torch.Tensor:
        """Hàm phạt khả vi đo tỷ lệ mặt nạ mềm của vật thể xâm lấn vào vùng gt_boxes (+ target_gap)."""
        if masks.ndim == 4:
            # Hỗ trợ cả (B, M, H, W) lẫn (B, 1, H, W)
            obj_masks = masks.clamp(min=0.0, max=1.0).sum(dim=1)  # (B, H, W)
        elif masks.ndim == 3:
            obj_masks = masks.clamp(min=0.0, max=1.0)
        else:
            raise ValueError(f"masks phải có 3 hoặc 4 chiều, nhận shape={tuple(masks.shape)}")

        bsz, height, width = obj_masks.shape
        device = obj_masks.device
        dtype = obj_masks.dtype
        gap = self.config.target_gap

        ys = torch.linspace(0.0, 1.0, steps=height, device=device, dtype=dtype).view(height, 1)
        xs = torch.linspace(0.0, 1.0, steps=width, device=device, dtype=dtype).view(1, width)

        penalties: List[torch.Tensor] = []
        for b in range(bsz):
            boxes = gt_boxes_list[b]
            if boxes is None or boxes.numel() == 0:
                penalties.append(obj_masks[b].sum() * 0.0)
                continue

            boxes_b = boxes.to(device=device, dtype=dtype)
            gt_union = torch.zeros((height, width), device=device, dtype=dtype)
            for k in range(boxes_b.shape[0]):
                x1 = (boxes_b[k, 0] - gap).clamp(0.0, 1.0)
                y1 = (boxes_b[k, 1] - gap).clamp(0.0, 1.0)
                x2 = (boxes_b[k, 2] + gap).clamp(0.0, 1.0)
                y2 = (boxes_b[k, 3] + gap).clamp(0.0, 1.0)
                in_box = (xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)
                gt_union = torch.maximum(gt_union, in_box.to(dtype))

            denom = gt_union.sum().clamp(min=1.0)
            penalties.append((obj_masks[b] * gt_union).sum() / denom)

        return torch.stack(penalties, dim=0).mean()