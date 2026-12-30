import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from phys_adv.constraints import (
    PhysicalConstraintProjector,
    ShapeConstraintConfig,
    load_opixray_palette,
    rgb_to_beer_lambert_mu,
)
from phys_adv.renderer import DifferentiableXRayRenderer, ParametricObjectBatch
from phys_adv.detectors import VictimModelAdapter

try:
    from advlab.advgan import AdvGANGenerator
except Exception:  # pragma: no cover
    AdvGANGenerator = None


from typing import Dict, List, Optional, Sequence, Tuple
import math
from typing import Dict, List, Optional, Sequence, Tuple
import torch
from phys_adv.constraints import (
    PhysicalConstraintProjector,
    ShapeConstraintConfig,
    build_mu_rgb_batch,
)
from phys_adv.detectors import VictimModelAdapter
from phys_adv.renderer import DifferentiableXRayRenderer, ParametricObjectBatch
from phys_adv.baggage_mask import (
    extract_baggage_region,
    baggage_outside_penalty_loss,
    project_centers_into_baggage_,
    compute_white_bg_bleed_ratio,
)



def _normalize_mu_rgb_tensor(
    mu_rgb: torch.Tensor,
    batch_size: int,
    num_objects: int,
    device: torch.device,
) -> torch.Tensor:
    t = mu_rgb.to(device=device, dtype=torch.float32)
    if t.ndim == 1:
        return t.view(1, 1, 3).repeat(batch_size, num_objects, 1)
    if t.ndim == 2:
        if t.shape[0] == num_objects:
            return t.unsqueeze(0).repeat(batch_size, 1, 1)
        if t.shape[0] == batch_size:
            return t.unsqueeze(1).repeat(1, num_objects, 1)
    if t.ndim == 3:
        return t.clone()
    raise ValueError(f"mu_rgb shape không hợp lệ: {tuple(t.shape)}")


def init_surrounding_objects(
    batch_size: int,
    num_objects: int,
    config: ShapeConstraintConfig,
    mu_rgb_single: torch.Tensor,
    gt_boxes_list: List[torch.Tensor],
    device: torch.device,
    restart_idx: int = 0,
    bag_safe_mask: Optional[torch.Tensor] = None,
) -> ParametricObjectBatch:
    """Khởi tạo M vật thể xung quanh vùng biên vật cấm và nằm gọn trong vùng hành lý (bag_safe_mask)."""
    centers = torch.zeros((batch_size, num_objects, 2), device=device, dtype=torch.float32)
    l_init = 0.5 * (config.l_min + config.l_max)
    w_init = 0.5 * (config.w_min + config.w_max)
    sizes = (
        torch.tensor([l_init, w_init], device=device, dtype=torch.float32)
        .view(1, 1, 2)
        .repeat(batch_size, num_objects, 1)
    )

    base_angles = torch.linspace(0.0, math.pi, steps=num_objects + 1, device=device)[:-1]
    angles = base_angles.view(1, num_objects).repeat(batch_size, 1) + restart_idx * 0.65
    depths = torch.full(
        (batch_size, num_objects),
        0.5 * (config.depth_min + config.depth_max),
        device=device,
        dtype=torch.float32,
    )
    mu_rgb = _normalize_mu_rgb_tensor(mu_rgb_single, batch_size, num_objects, device)

    shape_params: Optional[torch.Tensor] = None
    if config.shape_param_min is not None and config.shape_param_max is not None:
        if config.shape_type == "bezier_wire":
            signs = torch.tensor(
                [1.0 if (m + restart_idx) % 2 == 0 else -1.0 for m in range(num_objects)],
                device=device,
                dtype=torch.float32,
            )
            shape_params = (signs * config.default_shape_param).view(1, num_objects).repeat(
                batch_size, 1
            )
        else:
            shape_params = torch.full(
                (batch_size, num_objects),
                config.default_shape_param,
                device=device,
                dtype=torch.float32,
            )
        if restart_idx > 0:
            span = config.shape_param_max - config.shape_param_min
            shape_params = torch.clamp(
                shape_params + torch.randn_like(shape_params) * (0.1 * span),
                min=config.shape_param_min,
                max=config.shape_param_max,
            )

    directions = torch.tensor(
        [
            [0.0, -1.0],
            [0.0, 1.0],
            [-1.0, 0.0],
            [1.0, 0.0],
            [-0.7, -0.7],
            [0.7, 0.7],
            [-0.7, 0.7],
            [0.7, -0.7],
        ],
        device=device,
        dtype=torch.float32,
    )

    for b in range(batch_size):
        boxes = gt_boxes_list[b]
        if boxes is not None and boxes.numel() > 0:
            x1, y1, x2, y2 = boxes[0].to(device)
            bx, by = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            bw, bh = (x2 - x1), (y2 - y1)
            used_dirs = set()
            for m in range(num_objects):
                chosen = None
                for offset in range(len(directions)):
                    dir_idx = (m + restart_idx + offset) % len(directions)
                    if dir_idx in used_dirs:
                        continue
                    d = directions[dir_idx]
                    jitter = torch.randn(2, device=device) * 0.015
                    cx = (bx + d[0] * (0.5 * bw + 0.5 * l_init + config.target_gap) + jitter[0]).clamp(0.02, 0.98)
                    cy = (by + d[1] * (0.5 * bh + 0.5 * l_init + config.target_gap) + jitter[1]).clamp(0.02, 0.98)
                    if bag_safe_mask is not None:
                        h_m, w_m = bag_safe_mask.shape[1], bag_safe_mask.shape[2]
                        ix = min(max(int(round(float(cx.item()) * (w_m - 1))), 0), w_m - 1)
                        iy = min(max(int(round(float(cy.item()) * (h_m - 1))), 0), h_m - 1)
                        if bag_safe_mask[b, iy, ix].item() >= 0.5:
                            chosen = (cx, cy, dir_idx)
                            break
                    else:
                        chosen = (cx, cy, dir_idx)
                        break

                if chosen is not None:
                    centers[b, m, 0] = chosen[0]
                    centers[b, m, 1] = chosen[1]
                    used_dirs.add(chosen[2])
                elif bag_safe_mask is not None:
                    ys_in, xs_in = torch.where(bag_safe_mask[b] >= 0.5)
                    if len(xs_in) > 0:
                        pick = int(torch.randint(0, len(xs_in), (1,), device=device).item())
                        centers[b, m, 0] = (xs_in[pick].float() + 0.5) / bag_safe_mask.shape[2]
                        centers[b, m, 1] = (ys_in[pick].float() + 0.5) / bag_safe_mask.shape[1]
                    else:
                        centers[b, m, 0] = bx.clamp(0.05, 0.95)
                        centers[b, m, 1] = by.clamp(0.05, 0.95)
                else:
                    d = directions[(m + restart_idx) % len(directions)]
                    centers[b, m, 0] = (bx + d[0] * (0.5 * bw + 0.5 * l_init + config.target_gap)).clamp(0.05, 0.95)
                    centers[b, m, 1] = (by + d[1] * (0.5 * bh + 0.5 * l_init + config.target_gap)).clamp(0.05, 0.95)
        else:
            if bag_safe_mask is not None:
                ys_in, xs_in = torch.where(bag_safe_mask[b] >= 0.5)
                if len(xs_in) > 0:
                    picks = torch.randint(0, len(xs_in), (num_objects,), device=device)
                    centers[b, :, 0] = (xs_in[picks].float() + 0.5) / bag_safe_mask.shape[2]
                    centers[b, :, 1] = (ys_in[picks].float() + 0.5) / bag_safe_mask.shape[1]
                    continue
            centers[b] = torch.empty((num_objects, 2), device=device).uniform_(0.2, 0.8)

    return ParametricObjectBatch(
        centers=centers,
        sizes=sizes,
        angles=angles,
        depths=depths,
        mu_rgb=mu_rgb,
        shape_params=shape_params,
    )


def eot_pgd_physical_attack(
    victim: VictimModelAdapter,
    x: torch.Tensor,
    gt_boxes_list: List[torch.Tensor],
    labels: Optional[torch.Tensor] = None,
    shape_type: str = "stick",
    material_type: str | Sequence[str] = "iron_heavy_metal",
    palette_dir: str = "data/processed/palettes",
    num_objects: int = 1,
    steps: int = 60,
    eot_samples: int = 4,
    num_restarts: int = 3,
    lr_pos: float = 0.02,
    lr_size: float = 0.01,
    lr_angle: float = 0.12,
    lr_depth: float = 0.06,
    lr_shape: float = 0.03,
    overlap_weight: float = 5.0,
    max_area: Optional[float] = None,
    profile_25d: bool = False,
    optimize_shape_params: bool = True,
    use_mask_overlap: bool = False,
    enforce_aabb_non_overlap: bool = True,
    eval_eot_samples: int = 8,
    reference_depth: float = 1.0,
    enforce_baggage_region: bool = True,
    baggage_weight: float = 15.0,
    baggage_white_thresh: float = 0.95,
    baggage_erode_px: int = 8,
    clip_render_to_baggage: bool = True,
) -> Tuple[torch.Tensor, ParametricObjectBatch, Dict[str, float]]:
    """Tấn công đối kháng vật lý EOT-PGD khóa chặt vật cản trong vùng hành lý X-quang (không tràn nền trắng)."""
    device = x.device
    x_orig = x.detach()
    bsz = x_orig.size(0)
    n_eot = max(eot_samples, 1)

    config = ShapeConstraintConfig.from_shape_name(shape_type, max_area=max_area)
    projector = PhysicalConstraintProjector(config)
    renderer = DifferentiableXRayRenderer(
        shape_type=shape_type,
        profile_25d=profile_25d,
    ).to(device)

    bag_info = (
        extract_baggage_region(
            x_orig,
            white_thresh=baggage_white_thresh,
            erode_px=baggage_erode_px,
        )
        if enforce_baggage_region
        else None
    )
    bag_raw_mask = bag_info["raw_mask"] if bag_info is not None else None
    bag_safe_mask = bag_info["safe_mask"] if bag_info is not None else None
    bag_dist_out = bag_info["dist_out"] if bag_info is not None else None
    bag_nearest_yx = bag_info["nearest_yx"] if bag_info is not None else None
    bag_raw_4d = bag_raw_mask[:, None, :, :] if bag_raw_mask is not None else None

    def _project_params(p_batch: ParametricObjectBatch) -> None:
        if enforce_baggage_region and bag_safe_mask is not None:
            project_centers_into_baggage_(p_batch.centers, bag_safe_mask, bag_nearest_yx)
        projector.project(
            p_batch, gt_boxes_list, enforce_aabb_non_overlap=enforce_aabb_non_overlap
        )
        if enforce_baggage_region and bag_safe_mask is not None:
            project_centers_into_baggage_(p_batch.centers, bag_safe_mask, bag_nearest_yx)

    mu_rgb_batch = build_mu_rgb_batch(
        batch_size=bsz,
        material_types=material_type,
        num_objects=num_objects,
        palette_dir=palette_dir,
        reference_depth=reference_depth,
        device=device,
    )

    opt_shape_param = (
        optimize_shape_params
        and config.shape_param_min is not None
        and config.shape_param_max is not None
    )

    best_params = init_surrounding_objects(
        bsz, num_objects, config, mu_rgb_batch, gt_boxes_list, device,
        restart_idx=0, bag_safe_mask=bag_safe_mask,
    )
    _project_params(best_params)
    best_loss = torch.full((bsz,), float("inf"), device=device)

    for restart in range(max(num_restarts, 1)):
        params = init_surrounding_objects(
            bsz, num_objects, config, mu_rgb_batch, gt_boxes_list, device,
            restart_idx=restart, bag_safe_mask=bag_safe_mask,
        )
        _project_params(params)

        for step_idx in range(steps):
            decay = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step_idx / max(steps, 1)))
            params.centers.requires_grad_(True)
            params.sizes.requires_grad_(True)
            params.angles.requires_grad_(True)
            params.depths.requires_grad_(True)
            if opt_shape_param and params.shape_params is not None:
                params.shape_params.requires_grad_(True)

            for _ in range(n_eot):
                need_masks = use_mask_overlap or enforce_baggage_region
                if need_masks:
                    x_rendered, masks = renderer(
                        x_orig, params, apply_eot=True, return_masks=True
                    )
                    if enforce_baggage_region and clip_render_to_baggage and bag_raw_4d is not None:
                        x_rendered = x_orig * (1.0 - bag_raw_4d) + x_rendered * bag_raw_4d
                    atk_loss = victim.attack_loss(
                        x_rendered, labels=labels, gt_boxes=gt_boxes_list
                    )
                    total_loss = atk_loss.mean()
                    if use_mask_overlap:
                        pen_loss = projector.mask_non_overlap_penalty_loss(masks, gt_boxes_list)
                        total_loss = total_loss + overlap_weight * pen_loss
                    if enforce_baggage_region and bag_safe_mask is not None:
                        bag_pen = baggage_outside_penalty_loss(
                            masks, bag_safe_mask, bag_dist_out, reduction="mean"
                        )
                        total_loss = total_loss + baggage_weight * bag_pen
                    step_loss = total_loss / n_eot
                else:
                    x_rendered = renderer(x_orig, params, apply_eot=True)
                    atk_loss = victim.attack_loss(
                        x_rendered, labels=labels, gt_boxes=gt_boxes_list
                    )
                    step_loss = atk_loss.mean() / n_eot
                step_loss.backward()

            if not use_mask_overlap:
                pen_loss = projector.non_overlap_penalty_loss(params, gt_boxes_list)
                if pen_loss.requires_grad:
                    (overlap_weight * pen_loss).backward()

            with torch.no_grad():
                if params.centers.grad is not None:
                    params.centers.sub_((lr_pos * 1.4 * decay) * params.centers.grad.sign())
                if params.sizes.grad is not None:
                    params.sizes.sub_((lr_size * 1.4 * decay) * params.sizes.grad.sign())
                if params.angles.grad is not None:
                    params.angles.sub_((lr_angle * 1.4 * decay) * params.angles.grad.sign())
                if params.depths.grad is not None:
                    params.depths.sub_((lr_depth * 1.4 * decay) * params.depths.grad.sign())
                if (
                    opt_shape_param
                    and params.shape_params is not None
                    and params.shape_params.grad is not None
                ):
                    params.shape_params.sub_(
                        (lr_shape * 1.4 * decay) * params.shape_params.grad.sign()
                    )

                _project_params(params)

                x_clean_render, clean_masks = renderer(
                    x_orig, params, apply_eot=False, return_masks=True
                )
                if enforce_baggage_region and clip_render_to_baggage and bag_raw_4d is not None:
                    x_clean_render = x_orig * (1.0 - bag_raw_4d) + x_clean_render * bag_raw_4d

                cur_loss = victim.attack_loss(
                    x_clean_render, labels=labels, gt_boxes=gt_boxes_list
                )
                cur_score = cur_loss.clone()
                if not enforce_aabb_non_overlap:
                    cur_pen = projector.mask_non_overlap_penalty_loss(
                        clean_masks, gt_boxes_list
                    )
                    cur_score = cur_score + overlap_weight * cur_pen
                if enforce_baggage_region and bag_safe_mask is not None:
                    cur_bag_pen = baggage_outside_penalty_loss(
                        clean_masks, bag_safe_mask, bag_dist_out, reduction="none"
                    )
                    cur_score = cur_score + baggage_weight * cur_bag_pen

                improved = cur_score < best_loss
                if improved.any():
                    best_loss[improved] = cur_score[improved].detach()
                    best_params.centers[improved] = params.centers[improved].detach().clone()
                    best_params.sizes[improved] = params.sizes[improved].detach().clone()
                    best_params.angles[improved] = params.angles[improved].detach().clone()
                    best_params.depths[improved] = params.depths[improved].detach().clone()
                    if (
                        best_params.shape_params is not None
                        and params.shape_params is not None
                    ):
                        best_params.shape_params[improved] = (
                            params.shape_params[improved].detach().clone()
                        )

            params = params.clone_detached(requires_grad=False)

    with torch.no_grad():
        x_adv, best_masks = renderer(
            x_orig, best_params, apply_eot=False, return_masks=True
        )
        if enforce_baggage_region and clip_render_to_baggage and bag_raw_4d is not None:
            x_adv = x_orig * (1.0 - bag_raw_4d) + x_adv * bag_raw_4d
            eff_masks = best_masks * bag_raw_4d
        else:
            eff_masks = best_masks

        success_mask = victim.is_attack_success(x_adv, labels=labels, gt_boxes=gt_boxes_list)
        cov_stats = renderer.compute_coverage_stats(x_orig, x_adv, eff_masks)
        white_bleed_raw = (
            float(compute_white_bg_bleed_ratio(best_masks, bag_raw_mask).mean().item())
            if (enforce_baggage_region and bag_raw_mask is not None)
            else 0.0
        )

        if eval_eot_samples > 0:
            eot_hits = torch.zeros((bsz,), device=device, dtype=torch.float32)
            for _ in range(eval_eot_samples):
                x_eot = renderer(x_orig, best_params, apply_eot=True)
                if enforce_baggage_region and clip_render_to_baggage and bag_raw_4d is not None:
                    x_eot = x_orig * (1.0 - bag_raw_4d) + x_eot * bag_raw_4d
                eot_hits = eot_hits + victim.is_attack_success(
                    x_eot, labels=labels, gt_boxes=gt_boxes_list
                ).float()
            eot_asr = float((eot_hits / eval_eot_samples).mean().item())
        else:
            eot_asr = float(success_mask.float().mean().item())

        stats = {
            "asr": float(success_mask.float().mean().item()),
            "eot_asr": eot_asr,
            "mean_attack_loss": float(best_loss.mean().item()),
            "area_ratio": float(cov_stats["area_ratio"].mean().item()),
            "mean_attenuation": float(cov_stats["mean_attenuation"].mean().item()),
            "white_bleed_raw_pct": white_bleed_raw,
        }

    return x_adv.detach(), best_params, stats


def phys_advgan_placement_attack(
    victim: VictimModelAdapter,
    x: torch.Tensor,
    gt_boxes_list: List[torch.Tensor],
    labels: Optional[torch.Tensor] = None,
    shape_type: str = "stick",
    material_type: str = "iron_heavy_metal",
    palette_dir: str = "data/processed/palettes",
    iters: int = 30,
    lr: float = 1e-3,
    overlap_weight: float = 5.0,
    load_path: Optional[str] = None,
    save_path: Optional[str] = None,
) -> Tuple[torch.Tensor, ParametricObjectBatch]:
    """Nâng cấp từ `advgan_attack` trong Đồ án 1: dùng AdvGANGenerator dự đoán nhanh
    vị trí đặt và góc xoay (cx, cy, angle) của cái que/hộp trong 1 lần suy luận.
    """
    if AdvGANGenerator is None:
        raise RuntimeError("Không thể import AdvGANGenerator từ advlab.advgan.")

    device = x.device
    x_orig = x.detach()
    bsz, in_channels, _, _ = x_orig.shape

    config = (
        ShapeConstraintConfig.preset_stick()
        if shape_type == "stick"
        else ShapeConstraintConfig.preset_box()
    )
    projector = PhysicalConstraintProjector(config)
    renderer = DifferentiableXRayRenderer().to(device)

    rgb = load_opixray_palette(palette_dir=palette_dir, material_type=material_type, device=device)
    mu_rgb = rgb_to_beer_lambert_mu(rgb).view(1, 1, 3).repeat(bsz, 1, 1)

    G = AdvGANGenerator(in_channels=in_channels).to(device)
    # Đầu hồi quy nhẹ ánh xạ đặc trưng không gian G(x) -> 3 tham số (cx, cy, angle)
    regressor = nn.Sequential(
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(in_channels, 3),
    ).to(device)

    if load_path:
        try:
            ckpt = torch.load(load_path, map_location=device)
            G.load_state_dict(ckpt["G"], strict=False)
            regressor.load_state_dict(ckpt["regressor"], strict=False)
        except Exception:
            pass

    optimizer = torch.optim.Adam(list(G.parameters()) + list(regressor.parameters()), lr=lr)
    fixed_sizes = torch.tensor(
        [[[0.5 * (config.l_min + config.l_max), 0.5 * (config.w_min + config.w_max)]]],
        device=device,
    ).repeat(bsz, 1, 1)
    fixed_depths = torch.full(
        (bsz, 1), 0.5 * (config.depth_min + config.depth_max), device=device
    )

    for _ in range(max(iters, 0)):
        optimizer.zero_grad(set_to_none=True)
        feat = G(x_orig)
        raw_pred = regressor(feat)  # (B, 3)

        centers = torch.sigmoid(raw_pred[:, :2]).unsqueeze(1)  # (B, 1, 2) trong (0, 1)
        angles = (torch.tanh(raw_pred[:, 2]) * math.pi).unsqueeze(1)  # (B, 1)

        params = ParametricObjectBatch(
            centers=centers,
            sizes=fixed_sizes,
            angles=angles,
            depths=fixed_depths,
            mu_rgb=mu_rgb,
        )

        x_adv = renderer(x_orig, params, apply_eot=True)
        atk_loss = victim.attack_loss(x_adv, labels=labels, gt_boxes=gt_boxes_list).mean()
        pen_loss = projector.non_overlap_penalty_loss(params, gt_boxes_list)
        loss = atk_loss + overlap_weight * pen_loss

        loss.backward()
        optimizer.step()

    with torch.no_grad():
        raw_pred = regressor(G(x_orig))
        final_params = ParametricObjectBatch(
            centers=torch.sigmoid(raw_pred[:, :2]).unsqueeze(1),
            sizes=fixed_sizes.clone(),
            angles=(torch.tanh(raw_pred[:, 2]) * math.pi).unsqueeze(1),
            depths=fixed_depths.clone(),
            mu_rgb=mu_rgb,
        )
        projector.project(final_params, gt_boxes_list)
        x_adv = renderer(x_orig, final_params, apply_eot=False)

    if save_path:
        try:
            torch.save({"G": G.state_dict(), "regressor": regressor.state_dict()}, save_path)
        except Exception:
            pass

    return x_adv.detach(), final_params