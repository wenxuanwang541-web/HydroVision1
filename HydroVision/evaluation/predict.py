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
    parser = ArgumentParser(description="Run YOLO11 inference on images or videos.")
    parser.add_argument("--weights", default="weights/best.pt", help="Trained model path.")
    parser.add_argument("--source", required=True, help="Image, directory, video, or stream source.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold.")
    parser.add_argument("--device", default="", help="CUDA device, for example 0, or cpu. Empty means auto.")
    parser.add_argument("--project", default="runs/predict", help="Output project directory.")
    parser.add_argument("--name", default="exp", help="Output run name.")
    return parser.parse_args()


def main():
    args = parse_args()
    weights_path = Path(args.weights)
    project_path = Path(args.project)
    if not weights_path.is_absolute():
        weights_path = BASE_DIR / weights_path
    if not project_path.is_absolute():
        project_path = BASE_DIR / project_path
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    model = YOLO(str(weights_path))
    model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(project_path),
        name=args.name,
    )


if __name__ == "__main__":
    main()
