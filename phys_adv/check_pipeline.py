import argparse
from pathlib import Path
from typing import Optional

from PIL import Image
import torch
import torchvision.transforms.functional as TF

from phys_adv.constraints import (
    DEFAULT_XRAY_MATERIALS,
    PhysicalConstraintProjector,
    ShapeConstraintConfig,
    build_mu_rgb_batch,
)
from phys_adv.detectors import (
    FasterRCNNDetectorAdapter,
    RTDETRDetectorAdapter,
    VictimModelAdapter,
    YOLODetectorAdapter,
)
from phys_adv.eot_pgd import eot_pgd_physical_attack, init_surrounding_objects
from phys_adv.renderer import SUPPORTED_SHAPES, DifferentiableXRayRenderer


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_test_image(image_path: Optional[str], img_size: int, device: torch.device) -> torch.Tensor:
    if image_path is None:
        return torch.rand((1, 3, img_size, img_size), device=device)
    img = Image.open(image_path).convert("RGB").resize((img_size, img_size))
    tensor = TF.to_tensor(img).unsqueeze(0).to(device)
    return tensor


def check_renderer_and_constraints(device: torch.device, img_size: int) -> None:
    print("\n=== [1/3] Kiểm tra Renderer (7 hình dạng) & Constraints (7 vật liệu) ===")
    x = torch.rand((1, 3, img_size, img_size), device=device)
    gt_boxes = [torch.tensor([[0.35, 0.35, 0.65, 0.65]], device=device)]
    mats = list(DEFAULT_XRAY_MATERIALS.keys())

    for idx, shape in enumerate(SUPPORTED_SHAPES):
        mat = mats[idx % len(mats)]
        cfg = ShapeConstraintConfig.from_shape_name(shape, max_area=0.012)
        projector = PhysicalConstraintProjector(cfg)
        renderer = DifferentiableXRayRenderer(shape_type=shape, profile_25d=True).to(device)
        mu = build_mu_rgb_batch(1, mat, num_objects=2, device=device)

        params = init_surrounding_objects(1, 2, cfg, mu, gt_boxes, device)
        projector.project(params, gt_boxes)
        x_adv, masks = renderer(x, params, apply_eot=True, return_masks=True)
        pen = projector.mask_non_overlap_penalty_loss(masks, gt_boxes)
        cov = renderer.compute_coverage_stats(x, x_adv, masks)

        has_nan = bool(torch.isnan(x_adv).any().item() or torch.isnan(pen).item())
        print(
            f"  shape={shape:11s} | mat={mat:18s} | "
            f"range=[{x_adv.min().item():.3f}, {x_adv.max().item():.3f}] | "
            f"area={cov['area_ratio'].item():.4f} | mask_pen={pen.item():.5f} | nan={has_nan}"
        )
        assert not has_nan, f"Phát hiện NaN ở hình dạng {shape}!"


def check_adapter_grad_and_pred(
    adapter: VictimModelAdapter,
    name: str,
    x: torch.Tensor,
    gt_boxes: list[torch.Tensor],
    device: torch.device,
) -> None:
    cfg = ShapeConstraintConfig.from_shape_name("bezier_wire", max_area=0.012)
    renderer = DifferentiableXRayRenderer(shape_type="bezier_wire", profile_25d=True).to(device)
    mu = build_mu_rgb_batch(x.size(0), "iron_heavy_metal", num_objects=2, device=device)

    params = init_surrounding_objects(x.size(0), 2, cfg, mu, gt_boxes, device)
    params.centers.requires_grad_(True)
    params.sizes.requires_grad_(True)
    params.angles.requires_grad_(True)
    params.depths.requires_grad_(True)
    if params.shape_params is not None:
        params.shape_params.requires_grad_(True)

    x_adv = renderer(x, params, apply_eot=False)
    loss = adapter.attack_loss(x_adv, gt_boxes=gt_boxes)
    loss.mean().backward()

    grad_items = {
        "centers": params.centers.grad,
        "sizes": params.sizes.grad,
        "angles": params.angles.grad,
        "depths": params.depths.grad,
        "shape_params": params.shape_params.grad if params.shape_params is not None else None,
    }
    grad_summary = []
    for k, g in grad_items.items():
        if g is None:
            grad_summary.append(f"{k}=None")
        else:
            nan_flag = bool(torch.isnan(g).any().item())
            grad_summary.append(f"{k}={g.norm().item():.3e}(nan={nan_flag})")

    dets_clean = adapter.predict_detections(x)
    top_score = float(dets_clean[0]["scores"].max().item()) if dets_clean[0]["scores"].numel() > 0 else 0.0
    box_ok = True
    if dets_clean[0]["boxes"].numel() > 0:
        bmin = float(dets_clean[0]["boxes"].min().item())
        bmax = float(dets_clean[0]["boxes"].max().item())
        box_ok = (-1e-4 <= bmin) and (bmax <= 1.0 + 1e-4)

    print(
        f"  [{name}] loss={loss.detach().mean().item():.4f} | "
        f"clean_dets={len(dets_clean[0]['scores'])} (max_conf={top_score:.3f}, box_norm_ok={box_ok})"
    )
    print("    grads: " + ", ".join(grad_summary))


def check_pgd_smoke(
    adapter: VictimModelAdapter,
    name: str,
    x: torch.Tensor,
    gt_boxes: list[torch.Tensor],
) -> None:
    print(f"\n=== [3/3] Smoke test EOT-PGD (5 bước) trên {name} ===")
    x_adv, best_params, stats = eot_pgd_physical_attack(
        victim=adapter,
        x=x,
        gt_boxes_list=gt_boxes,
        shape_type="bezier_wire",
        material_type=["iron_heavy_metal", "organic_plastic"],
        num_objects=2,
        steps=5,
        eot_samples=2,
        num_restarts=1,
        max_area=0.012,
        profile_25d=True,
        use_mask_overlap=True,
        eval_eot_samples=2,
    )
    print(f"  x_adv shape={tuple(x_adv.shape)} | stats={stats}")
    print(
        f"  best shape_params={best_params.shape_params.detach().cpu().tolist() if best_params.shape_params is not None else None}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--image", type=str, default=None, help="Đường dẫn 1 ảnh OPIXray thật")
    parser.add_argument("--yolo8", type=str, default=None, help="File .pt của YOLOv8s")
    parser.add_argument("--yolo5", type=str, default=None, help="File .pt của YOLOv5s (Ultralytics)")
    parser.add_argument("--yolo5-format", default="yolov5u", choices=["yolov5u", "yolov5"])
    parser.add_argument("--rtdetr", type=str, default=None, help="File .pt của RT-DETR")
    parser.add_argument("--frcnn", type=str, default=None, help="File .pth của Faster R-CNN")
    parser.add_argument(
        "--dummy-frcnn",
        action="store_true",
        help="Khởi tạo Faster R-CNN chưa train (num_classes=6) để kiểm tra nhanh gradient/MPS",
    )
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"Thiết bị kiểm tra: {device}")
    check_renderer_and_constraints(device, args.img_size)

    x = load_test_image(args.image, args.img_size, device)
    gt_boxes = [torch.tensor([[0.35, 0.35, 0.65, 0.65]], device=device)]

    adapters: list[tuple[str, VictimModelAdapter]] = []
    if args.yolo8:
        from ultralytics import YOLO
        m = YOLO(args.yolo8).model.to(device)
        adapters.append(("YOLOv8s", YOLODetectorAdapter(m, yolo_format="yolov8")))
    if args.yolo5:
        from ultralytics import YOLO
        m = YOLO(args.yolo5).model.to(device)
        adapters.append(("YOLOv5s", YOLODetectorAdapter(m, yolo_format=args.yolo5_format)))
    if args.rtdetr:
        from ultralytics import RTDETR
        m = RTDETR(args.rtdetr).model.to(device)
        adapters.append(("RT-DETR", RTDETRDetectorAdapter(m, input_size=(640, 640))))
    if args.frcnn or args.dummy_frcnn:
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        m = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=6)
        if args.frcnn:
            ckpt = torch.load(args.frcnn, map_location="cpu", weights_only=False)
            state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            m.load_state_dict(state, strict=False)
        m = m.to(device)
        adapters.append(("FasterRCNN", FasterRCNNDetectorAdapter(m, conf_thresh=0.25)))

    if not adapters:
        print("\n=== [2/3] Bỏ qua kiểm tra Detector (chưa truyền --yolo8 / --yolo5 / --rtdetr / --dummy-frcnn) ===")
        return

    print("\n=== [2/3] Kiểm tra luồng Gradient & predict_detections trên các Adapter ===")
    for name, adapter in adapters:
        check_adapter_grad_and_pred(adapter, name, x, gt_boxes, device)

    first_name, first_adapter = adapters[0]
    check_pgd_smoke(first_adapter, first_name, x, gt_boxes)


if __name__ == "__main__":
    main()