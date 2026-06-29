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
    parser = ArgumentParser(description="Export YOLO11 weights for deployment.")
    parser.add_argument("--weights", default="weights/best.pt", help="Trained model path.")
    parser.add_argument("--format", default="onnx", choices=["onnx", "torchscript", "openvino", "engine"], help="Export format.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--half", action="store_true", help="Use FP16 export when supported.")
    parser.add_argument("--dynamic", action="store_true", help="Use dynamic input shape when supported.")
    return parser.parse_args()


def main():
    args = parse_args()
    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = BASE_DIR / weights_path
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    model = YOLO(str(weights_path))
    model.export(format=args.format, imgsz=args.imgsz, half=args.half, dynamic=args.dynamic)


if __name__ == "__main__":
    main()
