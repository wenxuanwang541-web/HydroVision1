from argparse import ArgumentParser
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT))

from ultralytics import YOLO

BASE_DIR = PROJECT_ROOT


def parse_args():
    parser = ArgumentParser(description="Evaluate a trained YOLO11 model.")
    parser.add_argument("--weights", default="weights/best.pt", help="Trained model path.")
    parser.add_argument("--data", default="datasets/floating_objects/data.yaml", help="Dataset YAML path.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Dataset split.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold.")
    parser.add_argument("--device", default="", help="CUDA device, for example 0, or cpu. Empty means auto.")
    return parser.parse_args()


def main():
    args = parse_args()
    weights_path = Path(args.weights)
    data_path = Path(args.data)
    if not weights_path.is_absolute():
        weights_path = BASE_DIR / weights_path
    if not data_path.is_absolute():
        data_path = BASE_DIR / data_path
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_path}")

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_path),
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        plots=True,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"mAP50: {float(metrics.box.map50):.4f}")
    print(f"mAP50-95: {float(metrics.box.map):.4f}")


if __name__ == "__main__":
    main()
