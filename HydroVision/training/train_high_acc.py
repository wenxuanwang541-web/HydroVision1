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
    parser = ArgumentParser(description="High accuracy YOLO11 training with class balance optimization.")
    parser.add_argument("--data", default="datasets/floating_objects/data.yaml", help="Dataset YAML path.")
    parser.add_argument("--model", default="yolo11s.pt", help="YOLO11 model name or checkpoint path.")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=800, help="Input image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--device", default="", help="CUDA device, e.g. 0, or cpu.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument("--project", default="runs/train", help="Output project directory.")
    parser.add_argument("--name", default="yolo11_floating_objects_class_balance", help="Experiment name.")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use pretrained weights.")
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data)
    model_path = Path(args.model)
    project_path = Path(args.project)
    if not data_path.is_absolute():
        data_path = BASE_DIR / data_path
    if not model_path.is_absolute():
        model_path = BASE_DIR / model_path
    if not project_path.is_absolute():
        project_path = BASE_DIR / project_path
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_path}")
    if not model_path.exists():
        print(f"Model not found locally: {model_path}")
        print("Will try to download from Ultralytics...")

    print("=" * 60)
    print("High Accuracy Training Configuration")
    print("=" * 60)
    print(f"Model:     {args.model}")
    print(f"Data:      {args.data}")
    print(f"Epochs:    {args.epochs}")
    print(f"Image Size: {args.imgsz}")
    print(f"Batch:     {args.batch}")
    print("=" * 60)

    model = YOLO(str(model_path))
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(project_path),
        name=args.name,
        pretrained=args.pretrained,
        patience=30,
        save=True,
        save_period=5,
        plots=True,
        val=True,
        exist_ok=False,
        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=1.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.2,
        copy_paste=0.15,
        auto_augment='randaugment',
        erasing=0.4,
        close_mosaic=10,
        cos_lr=True,
        amp=True,
        multi_scale=True,
        freeze=5,
        dropout=0.0,
        conf=0.001,
        iou=0.7,
        max_det=300,
        verbose=True,
        seed=42,
        deterministic=True,
    )

    print(f"\nTraining completed! Model saved to: {project_path / args.name / 'weights'}")


if __name__ == "__main__":
    main()