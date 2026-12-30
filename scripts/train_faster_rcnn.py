import argparse
import os
from pathlib import Path
import random
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import yaml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_yaml_splits(yaml_path: Path) -> Tuple[Path, Dict[str, Path], List[str]]:
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()

    splits: Dict[str, Path] = {}
    for key in ("train", "val", "test"):
        if key in cfg and cfg[key]:
            p = Path(cfg[key])
            splits[key] = p if p.is_absolute() else (root / p)

    raw_names = cfg["names"]
    if isinstance(raw_names, dict):
        class_names = [raw_names[k] for k in sorted(raw_names.keys())]
    else:
        class_names = list(raw_names)
    return root, splits, class_names


class YoloToFasterRCNNDataset(Dataset):
    """Đọc ảnh và nhãn YOLO (.txt) để huấn luyện Faster R-CNN với cùng split của YOLO/RT-DETR."""

    def __init__(self, images_dir: Path, augment: bool = False) -> None:
        self.images_dir = images_dir
        self.labels_dir = Path(str(images_dir).replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"))
        if self.labels_dir == images_dir:
            self.labels_dir = images_dir.parent.parent / "labels" / images_dir.name

        self.augment = augment
        self.img_paths = sorted(
            p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img_path = self.img_paths[idx]
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        tensor_img = TF.to_tensor(img)  # (3, H, W) trong [0, 1]

        lbl_path = self.labels_dir / f"{img_path.stem}.txt"
        boxes_list: List[List[float]] = []
        labels_list: List[int] = []

        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                x1 = max(0.0, (cx - 0.5 * bw) * w)
                y1 = max(0.0, (cy - 0.5 * bh) * h)
                x2 = min(float(w), (cx + 0.5 * bw) * w)
                y2 = min(float(h), (cy + 0.5 * bh) * h)
                if (x2 - x1) > 1.0 and (y2 - y1) > 1.0:
                    boxes_list.append([x1, y1, x2, y2])
                    # Torchvision dành lớp 0 cho nền -> dịch +1
                    labels_list.append(cls_id + 1)

        if boxes_list:
            boxes = torch.tensor(boxes_list, dtype=torch.float32)
            labels = torch.tensor(labels_list, dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        if self.augment and random.random() < 0.5:
            tensor_img = torch.flip(tensor_img, dims=[2])
            if boxes.numel() > 0:
                old_x1 = boxes[:, 0].clone()
                old_x2 = boxes[:, 2].clone()
                boxes[:, 0] = float(w) - old_x2
                boxes[:, 2] = float(w) - old_x1

        if self.augment and random.random() < 0.3:
            # Chỉ chỉnh sáng nhẹ, không xoay hue để giữ nguyên mã màu X-quang
            factor = random.uniform(0.9, 1.1)
            tensor_img = (tensor_img * factor).clamp(0.0, 1.0)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx], dtype=torch.int64),
        }
        return tensor_img, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_faster_rcnn(num_fg_classes: int, variant: str = "v1", min_size: int = 640, max_size: int = 800):
    num_classes = num_fg_classes + 1  # +1 cho lớp nền (0)
    if variant == "v2":
        model = fasterrcnn_resnet50_fpn_v2(
            weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
            min_size=min_size,
            max_size=max_size,
        )
    else:
        model = fasterrcnn_resnet50_fpn(
            weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
            min_size=min_size,
            max_size=max_size,
        )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def _box_iou_np(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / (area_a + area_b - inter + 1e-8)


def _compute_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


@torch.no_grad()
def evaluate_map50(
    model: torch.nn.Module,
    loader: DataLoader,
    num_fg_classes: int,
    device: torch.device,
    iou_thresh: float = 0.5,
    score_thresh: float = 0.05,
) -> Tuple[float, Dict[int, float]]:
    model.eval()
    preds_by_cls: Dict[int, List[Tuple[int, float, np.ndarray]]] = {
        c: [] for c in range(1, num_fg_classes + 1)
    }
    gts_by_cls: Dict[int, Dict[int, np.ndarray]] = {
        c: {} for c in range(1, num_fg_classes + 1)
    }
    total_gts_by_cls: Dict[int, int] = {c: 0 for c in range(1, num_fg_classes + 1)}

    img_counter = 0
    for images, targets in loader:
        images_dev = [img.to(device) for img in images]
        outputs = model(images_dev)

        for out, tgt in zip(outputs, targets):
            img_id = img_counter
            img_counter += 1

            gt_boxes = tgt["boxes"].numpy()
            gt_labels = tgt["labels"].numpy()
            for c in range(1, num_fg_classes + 1):
                c_boxes = gt_boxes[gt_labels == c]
                if len(c_boxes) > 0:
                    gts_by_cls[c][img_id] = c_boxes
                    total_gts_by_cls[c] += len(c_boxes)

            p_boxes = out["boxes"].detach().cpu().numpy()
            p_scores = out["scores"].detach().cpu().numpy()
            p_labels = out["labels"].detach().cpu().numpy()
            keep = p_scores >= score_thresh
            for box, sc, lb in zip(p_boxes[keep], p_scores[keep], p_labels[keep]):
                lb_int = int(lb)
                if lb_int in preds_by_cls:
                    preds_by_cls[lb_int].append((img_id, float(sc), box))

    aps: Dict[int, float] = {}
    for c in range(1, num_fg_classes + 1):
        n_gt = total_gts_by_cls[c]
        if n_gt == 0:
            continue
        preds = sorted(preds_by_cls[c], key=lambda item: item[1], reverse=True)
        if not preds:
            aps[c] = 0.0
            continue

        matched = {img_id: np.zeros(len(boxes), dtype=bool) for img_id, boxes in gts_by_cls[c].items()}
        tp = np.zeros(len(preds), dtype=np.float32)
        fp = np.zeros(len(preds), dtype=np.float32)

        for i, (img_id, _, p_box) in enumerate(preds):
            gt_boxes = gts_by_cls[c].get(img_id)
            if gt_boxes is None or len(gt_boxes) == 0:
                fp[i] = 1.0
                continue
            ious = _box_iou_np(p_box, gt_boxes)
            best_idx = int(np.argmax(ious))
            if ious[best_idx] >= iou_thresh and not matched[img_id][best_idx]:
                tp[i] = 1.0
                matched[img_id][best_idx] = True
            else:
                fp[i] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        rec = tp_cum / max(n_gt, 1)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)
        aps[c] = _compute_ap(rec, prec)

    mean_ap = float(np.mean(list(aps.values()))) if aps else 0.0
    return mean_ap, aps


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện Faster R-CNN trên OPIXray.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/detection_yolo/opixray.yaml"),
    )
    parser.add_argument("--variant", choices=["v1", "v2"], default="v1")
    parser.add_argument("--min-size", type=int, default=640)
    parser.add_argument("--max-size", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/checkpoints/detection/fasterrcnn_opixray_best.pth"),
    )
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    set_seed(args.seed)
    device = resolve_device(args.device)
    use_amp = device.type == "cuda"
    workers = 0 if device.type == "mps" else args.workers

    _, splits, class_names = load_yaml_splits(args.data)
    num_fg_classes = len(class_names)

    train_ds = YoloToFasterRCNNDataset(splits["train"], augment=True)
    val_ds = YoloToFasterRCNNDataset(splits["val"], augment=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    print(
        f"Huấn luyện Faster R-CNN ({args.variant}) | device={device} | "
        f"train={len(train_ds)}, val={len(val_ds)} | classes={class_names}"
    )

    model = build_faster_rcnn(
        num_fg_classes=num_fg_classes,
        variant=args.variant,
        min_size=args.min_size,
        max_size=args.max_size,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(
        params, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_map50 = -1.0
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        steps = 0

        for images, targets in train_loader:
            # Bỏ qua mẫu không có bounding box (tránh lỗi ở một số bản torchvision cũ)
            valid = [(im, tg) for im, tg in zip(images, targets) if tg["boxes"].numel() > 0]
            if not valid:
                continue
            imgs_dev = [im.to(device) for im, _ in valid]
            tgts_dev = [{k: v.to(device) for k, v in tg.items()} for _, tg in valid]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = model(imgs_dev, tgts_dev)
                losses = sum(loss for loss in loss_dict.values())

            if not torch.isfinite(losses):
                continue

            scaler.scale(losses).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(losses.item())
            steps += 1

        scheduler.step()
        avg_loss = running_loss / max(steps, 1)
        val_map50, per_cls = evaluate_map50(model, val_loader, num_fg_classes, device)
        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] | loss={avg_loss:.4f} | "
            f"val mAP@0.5={val_map50:.4f} | lr={lr_now:.5f} | {elapsed:.1f}s"
        )

        if val_map50 > best_map50:
            best_map50 = val_map50
            torch.save(
                {
                    "model": model.state_dict(),
                    "variant": args.variant,
                    "min_size": args.min_size,
                    "max_size": args.max_size,
                    "class_names": class_names,
                    "num_classes": num_fg_classes + 1,
                    "val_map50": best_map50,
                    "epoch": epoch,
                },
                args.out,
            )
            print(f"  -> Đã cập nhật checkpoint tốt nhất (val mAP@0.5={best_map50:.4f}) tại {args.out}")

    if args.eval_test and "test" in splits:
        ckpt = torch.load(args.out, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        test_ds = YoloToFasterRCNNDataset(splits["test"], augment=False)
        test_loader = DataLoader(
            test_ds, batch_size=args.batch, shuffle=False, num_workers=workers, collate_fn=collate_fn
        )
        test_map50, per_cls = evaluate_map50(model, test_loader, num_fg_classes, device)
        cls_str = ", ".join(
            f"{class_names[c - 1]}={ap:.3f}" for c, ap in sorted(per_cls.items())
        )
        print(f"[TEST FasterRCNN-{args.variant}] mAP@0.5={test_map50:.4f} | {cls_str}")


if __name__ == "__main__":
    main()