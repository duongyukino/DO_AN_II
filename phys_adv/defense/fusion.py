import numpy as np


def _box_iou_xyxy(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area1 + area2 - inter, 1e-9)


def weighted_boxes_fusion(
    boxes_list,
    scores_list,
    labels_list,
    weights=None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.15,
    mode: str = "wbf",
):
    """
    Hợp nhất hộp khung từ nhiều mô hình phát hiện vật thể.
    - boxes_list: list các mảng (Ni, 4) dạng [x1, y1, x2, y2]
    - scores_list: list các mảng (Ni,) độ tự tin trong [0, 1]
    - labels_list: list các mảng (Ni,) nhãn lớp nguyên
    - mode:
        * "wbf": điểm chuẩn WBF = tổng(s_i * w_i) / tổng(w_all) (cân bằng Precision/Recall)
        * "or":  điểm an ninh = max(s_i) trong cụm (ưu tiên Recall, chống tấn công ẩn giấu)
    Trả về: fused_boxes, fused_scores, fused_labels, disagreement_scores
    """
    num_models = len(boxes_list)
    if weights is None:
        weights = [1.0] * num_models
    weights = np.asarray(weights, dtype=np.float32)
    total_weight = float(weights.sum())

    # Gom tất cả các hộp vượt ngưỡng sơ lọc
    candidates = []
    for m_idx in range(num_models):
        boxes = np.asarray(boxes_list[m_idx], dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(scores_list[m_idx], dtype=np.float32).reshape(-1)
        labels = np.asarray(labels_list[m_idx], dtype=np.int64).reshape(-1)
        keep = scores >= skip_box_thr
        for b, s, l in zip(boxes[keep], scores[keep], labels[keep]):
            candidates.append((float(s * weights[m_idx]), float(s), int(l), int(m_idx), b))

    if not candidates:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
        )

    # Sắp xếp giảm dần theo điểm có trọng số
    candidates.sort(key=lambda x: x[0], reverse=True)

    clusters = []  # mỗi cụm: {"label": int, "members": list, "avg_box": np.ndarray}
    for w_score, raw_score, label, m_idx, box in candidates:
        best_c = -1
        best_iou = -1.0
        for c_idx, c in enumerate(clusters):
            if c["label"] != label:
                continue
            iou = float(_box_iou_xyxy(box, c["avg_box"][None, :])[0])
            if iou >= iou_thr and iou > best_iou:
                best_iou = iou
                best_c = c_idx

        if best_c == -1:
            clusters.append({
                "label": label,
                "members": [(w_score, raw_score, m_idx, box)],
                "avg_box": box.copy(),
            })
        else:
            c = clusters[best_c]
            c["members"].append((w_score, raw_score, m_idx, box))
            ws = np.array([m[0] for m in c["members"]], dtype=np.float32)
            bs = np.stack([m[3] for m in c["members"]], axis=0)
            c["avg_box"] = (bs * ws[:, None]).sum(axis=0) / np.maximum(ws.sum(), 1e-9)

    out_boxes, out_scores, out_labels, out_disagree = [], [], [], []
    for c in clusters:
        # Điểm lớn nhất mỗi mô hình đóng góp vào cụm (0 nếu mô hình bỏ sót vật thể)
        per_model_max = np.zeros(num_models, dtype=np.float32)
        for _, raw_score, m_idx, _ in c["members"]:
            if raw_score > per_model_max[m_idx]:
                per_model_max[m_idx] = raw_score

        if mode == "or":
            fused_score = float(per_model_max.max())
        else:
            fused_score = float((per_model_max * weights).sum() / max(total_weight, 1e-9))

        # Độ bất đồng = chênh lệch giữa mô hình tự tin nhất và mô hình bị mù/thấp nhất
        disagreement = float(per_model_max.max() - per_model_max.min())

        out_boxes.append(c["avg_box"])
        out_scores.append(min(1.0, fused_score))
        out_labels.append(c["label"])
        out_disagree.append(disagreement)

    order = np.argsort(out_scores)[::-1]
    return (
        np.stack(out_boxes, axis=0)[order],
        np.array(out_scores, dtype=np.float32)[order],
        np.array(out_labels, dtype=np.int64)[order],
        np.array(out_disagree, dtype=np.float32)[order],
    )
