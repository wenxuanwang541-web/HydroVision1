import torch


def soft_nms(boxes, scores, sigma=0.5, threshold=0.001, top_k=-1):
    n = boxes.size(0)
    indices = torch.arange(n, dtype=torch.float32, device=boxes.device)
    boxes = boxes.clone()
    scores = scores.clone()

    for i in range(n):
        max_idx = i + (scores[i:].max(dim=0)[1])
        if i != max_idx:
            boxes[i], boxes[max_idx] = boxes[max_idx].clone(), boxes[i].clone()
            scores[i], scores[max_idx] = scores[max_idx].clone(), scores[i].clone()
            indices[i], indices[max_idx] = indices[max_idx].clone(), indices[i].clone()

        box_i = boxes[i]
        area_i = (box_i[2] - box_i[0]) * (box_i[3] - box_i[1])

        for j in range(i + 1, n):
            box_j = boxes[j]
            inter_x1 = max(box_i[0], box_j[0])
            inter_y1 = max(box_i[1], box_j[1])
            inter_x2 = min(box_i[2], box_j[2])
            inter_y2 = min(box_i[3], box_j[3])

            inter_w = max(0, inter_x2 - inter_x1)
            inter_h = max(0, inter_y2 - inter_y1)
            inter_area = inter_w * inter_h

            union_area = area_i + (box_j[2] - box_j[0]) * (box_j[3] - box_j[1]) - inter_area
            iou = inter_area / (union_area + 1e-7)

            decay = torch.exp(-(iou ** 2) / sigma)
            scores[j] *= decay

    mask = scores > threshold
    boxes = boxes[mask]
    scores = scores[mask]
    indices = indices[mask]

    if top_k > 0 and boxes.size(0) > top_k:
        _, sort_indices = scores.sort(descending=True)
        boxes = boxes[sort_indices[:top_k]]
        scores = scores[sort_indices[:top_k]]
        indices = indices[sort_indices[:top_k]]

    return boxes, scores, indices