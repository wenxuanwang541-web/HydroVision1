import os
import numpy as np
from pathlib import Path
from argparse import ArgumentParser


def iou(box, clusters):
    x = np.minimum(clusters[:, 0], box[0])
    y = np.minimum(clusters[:, 1], box[1])
    if np.count_nonzero(x == 0) > 0 or np.count_nonzero(y == 0) > 0:
        raise ValueError("Box has zero area")
    intersection = x * y
    box_area = box[0] * box[1]
    cluster_area = clusters[:, 0] * clusters[:, 1]
    iou_ = intersection / (box_area + cluster_area - intersection)
    return iou_


def kmeans(boxes, k, dist=np.median):
    rows = boxes.shape[0]
    distances = np.empty((rows, k))
    last_clusters = np.zeros((rows,))

    np.random.seed(42)
    clusters = boxes[np.random.choice(rows, k, replace=False)]

    while True:
        for i in range(rows):
            distances[i] = 1 - iou(boxes[i], clusters)

        nearest_clusters = np.argmin(distances, axis=1)

        if (last_clusters == nearest_clusters).all():
            break

        for cluster in range(k):
            clusters[cluster] = dist(boxes[nearest_clusters == cluster], axis=0)

        last_clusters = nearest_clusters

    return clusters


def load_labels(label_dir):
    boxes = []
    for label_file in label_dir.glob("*.txt"):
        with open(label_file, "r") as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    w = float(parts[3])
                    h = float(parts[4])
                    if w > 0 and h > 0:
                        boxes.append([w, h])
    return np.array(boxes)


def compute_avg_iou(boxes, clusters):
    iou_sum = 0
    for box in boxes:
        iou_sum += np.max(iou(box, clusters))
    return iou_sum / boxes.shape[0]


def main():
    parser = ArgumentParser(description="K-Means anchor clustering for YOLO")
    parser.add_argument("--data", default="datasets/floating_objects/data.yaml", help="Dataset YAML path")
    parser.add_argument("--k", type=int, default=9, help="Number of clusters")
    parser.add_argument("--img-size", type=int, default=640, help="Image size")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / args.data

    label_dirs = [
        base_dir / "datasets" / "floating_objects" / "labels" / "train",
        base_dir / "datasets" / "floating_objects" / "labels" / "val",
        base_dir / "datasets" / "floating_objects" / "labels" / "test",
    ]

    all_boxes = []
    for label_dir in label_dirs:
        if label_dir.exists():
            boxes = load_labels(label_dir)
            all_boxes.append(boxes)

    if len(all_boxes) == 0:
        print("No labels found!")
        return

    all_boxes = np.concatenate(all_boxes, axis=0)
    print(f"Loaded {all_boxes.shape[0]} boxes")

    clusters = kmeans(all_boxes, args.k)
    clusters = clusters[np.argsort(clusters[:, 0] * clusters[:, 1])]

    avg_iou = compute_avg_iou(all_boxes, clusters)
    print(f"\nAverage IoU: {avg_iou:.4f}")
    print(f"\n{args.k} Anchor Boxes (normalized):")
    for i, (w, h) in enumerate(clusters):
        print(f"  [{w:.4f}, {h:.4f}]")

    print(f"\n{args.k} Anchor Boxes (pixels, {args.img_size}x{args.img_size}):")
    for i, (w, h) in enumerate(clusters):
        print(f"  [{int(w * args.img_size)}, {int(h * args.img_size)}]")

    print(f"\nUpdated anchors for data.yaml:")
    anchors_str = ", ".join([f"[{int(w * args.img_size)}, {int(h * args.img_size)}]" for w, h in clusters])
    print(f"anchors:\n  - [{anchors_str[:60]}...]")


if __name__ == "__main__":
    main()