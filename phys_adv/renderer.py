import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


SUPPORTED_SHAPES = (
    "box",
    "stick",
    "capsule",
    "hollow_box",
    "ring",
    "l_shape",
    "bezier_wire",
)


@dataclass
class ParametricObjectBatch:
    """Tham số hình học và vật liệu của M vật thể trên batch B ảnh.

    Tất cả tọa độ không gian được chuẩn hóa về [0, 1] theo (W, H) của ảnh:
      - centers:      (B, M, 2) -> (cx, cy)
      - sizes:        (B, M, 2) -> (length l, width w)
      - angles:       (B, M)    -> góc xoay alpha (radian)
      - depths:       (B, M)    -> độ dày hiệu dụng d
      - mu_rgb:       (B, M, 3) -> hệ số suy giảm tia X theo 3 kênh (R, G, B)
      - shape_params: (B, M)    -> tham số phụ tùy chọn cho hình dạng mới:
            * hollow_box / ring: tỷ lệ bề dày thành wall_ratio trong (0.05, 0.90)
            * l_shape:           tỷ lệ bề rộng nhánh arm_ratio trong (0.10, 0.60)
            * bezier_wire:       độ cong bend trong [-1.0, 1.0]
    """

    centers: torch.Tensor
    sizes: torch.Tensor
    angles: torch.Tensor
    depths: torch.Tensor
    mu_rgb: torch.Tensor
    shape_params: Optional[torch.Tensor] = None

    def clone_detached(
        self,
        requires_grad: bool = True,
        shape_params_grad: Optional[bool] = None,
    ) -> "ParametricObjectBatch":
        if shape_params_grad is None:
            shape_params_grad = requires_grad
        cloned_shape_params = (
            self.shape_params.detach().clone().requires_grad_(shape_params_grad)
            if self.shape_params is not None
            else None
        )
        return ParametricObjectBatch(
            centers=self.centers.detach().clone().requires_grad_(requires_grad),
            sizes=self.sizes.detach().clone().requires_grad_(requires_grad),
            angles=self.angles.detach().clone().requires_grad_(requires_grad),
            depths=self.depths.detach().clone().requires_grad_(requires_grad),
            mu_rgb=self.mu_rgb.detach().clone().requires_grad_(False),
            shape_params=cloned_shape_params,
        )


class DifferentiableXRayRenderer(nn.Module):
    """Bộ kết xuất (renderer) vật thể 2D/2.5D khả vi cho miền ảnh X-quang an ninh.

    Hỗ trợ nhiều họ hình dạng dựa trên SDF (box/stick, capsule, hollow_box, ring,
    l_shape, bezier_wire), biên dạng độ dày 2.5D và hòa trộn theo Beer-Lambert.
    """

    def __init__(
        self,
        shape_type: str = "box",
        sharpness: float = 450.0,
        corner_radius: float = 0.002,
        default_wall_ratio: float = 0.28,
        default_arm_ratio: float = 0.32,
        default_bezier_bend: float = 0.45,
        bezier_segments: int = 12,
        smooth_union_k: float = 200.0,
        profile_25d: bool = False,
        eot_shift_std: float = 0.008,
        eot_angle_std: float = math.radians(10.0),
        eot_scale_std: float = 0.05,
        eot_depth_std: float = 0.05,
    ) -> None:
        super().__init__()
        if shape_type not in SUPPORTED_SHAPES:
            raise ValueError(
                f"shape_type không hợp lệ: {shape_type}. Hỗ trợ: {SUPPORTED_SHAPES}"
            )
        self.shape_type = shape_type
        self.sharpness = sharpness
        self.corner_radius = corner_radius
        self.default_wall_ratio = default_wall_ratio
        self.default_arm_ratio = default_arm_ratio
        self.default_bezier_bend = default_bezier_bend
        self.bezier_segments = bezier_segments
        self.smooth_union_k = smooth_union_k
        self.profile_25d = profile_25d
        self.eot_shift_std = eot_shift_std
        self.eot_angle_std = eot_angle_std
        self.eot_scale_std = eot_scale_std
        self.eot_depth_std = eot_depth_std
        self._grid_cache: Dict[
            Tuple[int, int, torch.device, torch.dtype],
            Tuple[torch.Tensor, torch.Tensor],
        ] = {}

    def _build_grid(
        self, height: int, width: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (height, width, device, dtype)
        if key not in self._grid_cache:
            ys = torch.linspace(0.0, 1.0, steps=height, device=device, dtype=dtype)
            xs = torch.linspace(0.0, 1.0, steps=width, device=device, dtype=dtype)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            self._grid_cache[key] = (grid_x, grid_y)
        return self._grid_cache[key]

    def _apply_eot_jitter(
        self, params: ParametricObjectBatch
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tạo nhiễu biến đổi vật lý nhẹ (EOT) khả vi trong quá trình tối ưu."""
        centers = params.centers + torch.randn_like(params.centers) * self.eot_shift_std
        scale_jitter = 1.0 + torch.randn_like(params.sizes) * self.eot_scale_std
        sizes = params.sizes * torch.clamp(scale_jitter, min=0.85, max=1.15)
        angles = params.angles + torch.randn_like(params.angles) * self.eot_angle_std
        depth_jitter = 1.0 + torch.randn_like(params.depths) * self.eot_depth_std
        depths = params.depths * torch.clamp(depth_jitter, min=0.85, max=1.15)
        return centers, sizes, angles, depths

    def _get_shape_param(
        self,
        params: ParametricObjectBatch,
        default_val: float,
        min_val: float,
        max_val: float,
    ) -> torch.Tensor:
        if params.shape_params is None:
            val = torch.full_like(params.angles, default_val)
        else:
            val = params.shape_params
        return torch.clamp(val, min=min_val, max=max_val)[..., None, None]

    # ------------------------------------------------------------------
    # Các hàm SDF trong hệ tọa độ cục bộ (u, v) đã tịnh tiến và xoay
    # ------------------------------------------------------------------

    def _sdf_box(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        half_l: torch.Tensor,
        half_w: torch.Tensor,
        corner_radius: float,
    ) -> torch.Tensor:
        r = torch.clamp(
            torch.minimum(
                torch.full_like(half_l, corner_radius),
                torch.minimum(half_l, half_w),
            ),
            min=0.0,
        )
        qu = torch.abs(u) - (half_l - r)
        qv = torch.abs(v) - (half_w - r)
        outside_dist = torch.sqrt(
            torch.clamp(qu, min=0.0) ** 2 + torch.clamp(qv, min=0.0) ** 2 + 1e-12
        )
        inside_dist = torch.clamp(torch.maximum(qu, qv), max=0.0)
        return outside_dist + inside_dist - r

    def _sdf_capsule(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        half_l: torch.Tensor,
        half_w: torch.Tensor,
    ) -> torch.Tensor:
        radius = torch.clamp(half_w, min=1e-5)
        half_seg = torch.clamp(half_l - radius, min=0.0)
        u_clamped = torch.minimum(torch.maximum(u, -half_seg), half_seg)
        return torch.sqrt((u - u_clamped) ** 2 + v ** 2 + 1e-12) - radius

    def _sdf_hollow_box(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        half_l: torch.Tensor,
        half_w: torch.Tensor,
        wall_ratio: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        wall_t = wall_ratio * torch.minimum(half_l, half_w)
        d_outer = self._sdf_box(u, v, half_l, half_w, self.corner_radius)
        inner_hl = torch.clamp(half_l - wall_t, min=1e-5)
        inner_hw = torch.clamp(half_w - wall_t, min=1e-5)
        d_inner = self._sdf_box(u, v, inner_hl, inner_hw, 0.5 * self.corner_radius)
        return torch.maximum(d_outer, -d_inner), 0.5 * wall_t

    def _sdf_ring(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        half_l: torch.Tensor,
        half_w: torch.Tensor,
        wall_ratio: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vành khuyên tròn (khi l == w) hoặc khung oval rỗng (khi l > w)."""
        wall_t = wall_ratio * torch.minimum(half_l, half_w)
        d_outer = self._sdf_capsule(u, v, half_l, half_w)
        inner_hl = torch.clamp(half_l - wall_t, min=1e-5)
        inner_hw = torch.clamp(half_w - wall_t, min=1e-5)
        d_inner = self._sdf_capsule(u, v, inner_hl, inner_hw)
        return torch.maximum(d_outer, -d_inner), 0.5 * wall_t

    def _sdf_l_shape(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        half_l: torch.Tensor,
        half_w: torch.Tensor,
        arm_ratio: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        half_t = arm_ratio * torch.minimum(half_l, half_w)
        d_horiz = self._sdf_box(u, v + half_w - half_t, half_l, half_t, self.corner_radius)
        d_vert = self._sdf_box(u + half_l - half_t, v, half_t, half_w, self.corner_radius)
        k = self.smooth_union_k
        sdf = -torch.logsumexp(torch.stack([-k * d_horiz, -k * d_vert], dim=0), dim=0) / k
        return sdf, half_t

    def _sdf_bezier_wire(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        half_l: torch.Tensor,
        half_w: torch.Tensor,
        bend: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Dây uốn cong bậc hai đi qua (-half_l, 0), đỉnh (0, bend*half_l), (half_l, 0)."""
        radius = torch.clamp(half_w, min=1e-5)
        apex = bend * half_l
        n_seg = self.bezier_segments
        min_dist_sq: Optional[torch.Tensor] = None

        for idx in range(n_seg):
            t0 = idx / n_seg
            t1 = (idx + 1) / n_seg
            ax = half_l * (2.0 * t0 - 1.0)
            ay = 4.0 * t0 * (1.0 - t0) * apex
            bx = half_l * (2.0 * t1 - 1.0)
            by = 4.0 * t1 * (1.0 - t1) * apex

            pax = u - ax
            pay = v - ay
            bax = bx - ax
            bay = by - ay
            denom = bax * bax + bay * bay + 1e-12
            proj = torch.clamp((pax * bax + pay * bay) / denom, min=0.0, max=1.0)

            dx_seg = pax - proj * bax
            dy_seg = pay - proj * bay
            dist_sq = dx_seg * dx_seg + dy_seg * dy_seg
            min_dist_sq = (
                dist_sq if min_dist_sq is None else torch.minimum(min_dist_sq, dist_sq)
            )

        assert min_dist_sq is not None
        sdf = torch.sqrt(min_dist_sq + 1e-12) - radius
        return sdf, radius

    def _compute_sdf_and_radius(
        self,
        params: ParametricObjectBatch,
        height: int,
        width: int,
        shape_type: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        active_shape = shape_type or self.shape_type
        if active_shape not in SUPPORTED_SHAPES:
            raise ValueError(f"shape_type không hợp lệ: {active_shape}")

        centers, sizes, angles = params.centers, params.sizes, params.angles
        device, dtype = centers.device, centers.dtype
        grid_x, grid_y = self._build_grid(height, width, device, dtype)

        cx = centers[..., 0][..., None, None]
        cy = centers[..., 1][..., None, None]
        half_l = torch.clamp(0.5 * sizes[..., 0][..., None, None], min=1e-5)
        half_w = torch.clamp(0.5 * sizes[..., 1][..., None, None], min=1e-5)
        cos_a = torch.cos(angles)[..., None, None]
        sin_a = torch.sin(angles)[..., None, None]

        dx = grid_x[None, None, :, :] - cx
        dy = grid_y[None, None, :, :] - cy
        u = dx * cos_a + dy * sin_a
        v = -dx * sin_a + dy * cos_a

        if active_shape in ("box", "stick"):
            sdf = self._sdf_box(u, v, half_l, half_w, self.corner_radius)
            eff_radius = torch.minimum(half_l, half_w)
        elif active_shape == "capsule":
            sdf = self._sdf_capsule(u, v, half_l, half_w)
            eff_radius = half_w
        elif active_shape == "hollow_box":
            wall_ratio = self._get_shape_param(
                params, self.default_wall_ratio, 0.05, 0.90
            )
            sdf, eff_radius = self._sdf_hollow_box(u, v, half_l, half_w, wall_ratio)
        elif active_shape == "ring":
            wall_ratio = self._get_shape_param(
                params, self.default_wall_ratio, 0.05, 0.90
            )
            sdf, eff_radius = self._sdf_ring(u, v, half_l, half_w, wall_ratio)
        elif active_shape == "l_shape":
            arm_ratio = self._get_shape_param(
                params, self.default_arm_ratio, 0.10, 0.60
            )
            sdf, eff_radius = self._sdf_l_shape(u, v, half_l, half_w, arm_ratio)
        else:  # bezier_wire
            bend = self._get_shape_param(
                params, self.default_bezier_bend, -1.0, 1.0
            )
            sdf, eff_radius = self._sdf_bezier_wire(u, v, half_l, half_w, bend)

        return sdf, eff_radius

    def _compute_thickness_profile(
        self, sdf: torch.Tensor, eff_radius: torch.Tensor
    ) -> torch.Tensor:
        """Biên dạng độ dày 2.5D dạng tiết diện tròn chuẩn hóa về (0, 1]."""
        delta_norm = torch.clamp(
            -sdf / torch.clamp(eff_radius, min=1e-5), min=0.0, max=1.0
        )
        return torch.sqrt(torch.clamp(1.0 - (1.0 - delta_norm) ** 2, min=0.0) + 1e-4)

    def compute_soft_masks(
        self,
        params: ParametricObjectBatch,
        height: int,
        width: int,
        apply_eot: bool = False,
        shape_type: Optional[str] = None,
    ) -> torch.Tensor:
        """Tính mặt nạ mềm M(x, y) thuộc (0, 1) có kích thước (B, M, H, W)."""
        if apply_eot:
            centers, sizes, angles, depths = self._apply_eot_jitter(params)
            eval_params = ParametricObjectBatch(
                centers=centers,
                sizes=sizes,
                angles=angles,
                depths=depths,
                mu_rgb=params.mu_rgb,
                shape_params=params.shape_params,
            )
        else:
            eval_params = params

        sdf, _ = self._compute_sdf_and_radius(
            eval_params, height, width, shape_type=shape_type
        )
        return torch.sigmoid(-self.sharpness * sdf)

    def forward(
        self,
        images: torch.Tensor,
        params: ParametricObjectBatch,
        apply_eot: bool = False,
        return_masks: bool = False,
        shape_type: Optional[str] = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Ghép vật thể phụ trợ vào batch ảnh X-quang."""
        _, _, height, width = images.shape
        if apply_eot:
            centers, sizes, angles, depths = self._apply_eot_jitter(params)
            eval_params = ParametricObjectBatch(
                centers=centers,
                sizes=sizes,
                angles=angles,
                depths=depths,
                mu_rgb=params.mu_rgb,
                shape_params=params.shape_params,
            )
        else:
            depths = params.depths
            eval_params = params

        sdf, eff_radius = self._compute_sdf_and_radius(
            eval_params, height, width, shape_type=shape_type
        )
        masks = torch.sigmoid(-self.sharpness * sdf)

        if self.profile_25d:
            profile = self._compute_thickness_profile(sdf, eff_radius)
            effective_masks = masks * profile
        else:
            effective_masks = masks

        optical_depth = (
            effective_masks[:, :, None, :, :]
            * depths[:, :, None, None, None]
            * params.mu_rgb[:, :, :, None, None]
        ).sum(dim=1)

        attenuation = torch.exp(-optical_depth)
        adv_images = torch.clamp(images * attenuation, min=0.0, max=1.0)

        if return_masks:
            return adv_images, masks
        return adv_images

    @torch.no_grad()
    def compute_coverage_stats(
        self,
        images: torch.Tensor,
        adv_images: torch.Tensor,
        masks: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Tính tỷ lệ diện tích che phủ và mức làm tối trung bình trên mỗi ảnh."""
        union_mask = torch.clamp(masks.sum(dim=1), max=1.0)  # (B, H, W)
        area_ratio = union_mask.mean(dim=(1, 2))  # (B,)
        delta_i = (images - adv_images).abs().mean(dim=1)  # (B, H, W)
        mean_attenuation = (delta_i * union_mask).sum(dim=(1, 2)) / (
            union_mask.sum(dim=(1, 2)) + 1e-8
        )
        return {
            "area_ratio": area_ratio,
            "mean_attenuation": mean_attenuation,
        }