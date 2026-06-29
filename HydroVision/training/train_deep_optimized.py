from argparse import ArgumentParser
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT))

from ultralytics import YOLO
import torch

BASE_DIR = PROJECT_ROOT


def parse_args():
    parser = ArgumentParser(description="Deep optimized YOLO11 training for floating-object detection.")
    
    parser.add_argument("--model", default="yolo11s.pt", help="YOLO11 model name or checkpoint path.")
    parser.add_argument("--data", default="datasets/floating_objects/data.yaml", help="Dataset YAML path.")
    
    parser.add_argument("--epochs", type=int, default=300, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size. Use -1 for auto.")
    parser.add_argument("--device", default="", help="CUDA device, e.g. 0, or cpu.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers (0 for Windows stability).")
    parser.add_argument("--project", default="runs/train", help="Output project directory.")
    parser.add_argument("--name", default="yolo11_floating_objects_deep_optimized", help="Experiment name.")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use pretrained weights.")
    
    parser.add_argument("--optimizer", default="AdamW", choices=["SGD", "Adam", "AdamW"], help="Optimizer.")
    parser.add_argument("--lr0", type=float, default=0.0005, help="Initial learning rate.")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate fraction.")
    
    parser.add_argument("--mixup", type=float, default=0.2, help="Mixup augmentation probability.")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability.")
    parser.add_argument("--degrees", type=float, default=15.0, help="Rotation degrees.")
    parser.add_argument("--scale", type=float, default=0.5, help="Scale range.")
    
    parser.add_argument("--patience", type=int, default=60, help="Early stopping patience.")
    parser.add_argument("--freeze", type=int, default=10, help="Freeze first N layers initially.")
    
    return parser.parse_args()


def check_gpu():
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU: {gpu_count}x {gpu_name} (Memory: {gpu_mem:.1f} GB)")
        return True
    else:
        print("WARNING: No GPU detected. Training will be slow on CPU.")
        return False


def main():
    args = parse_args()
    
    print("=" * 70)
    print("Deep Optimized YOLO11 Training Script")
    print("=" * 70)
    
    check_gpu()
    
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
    
    print(f"\nTraining Configuration:")
    print(f"  Model:         {args.model}")
    print(f"  Dataset:       {data_path}")
    print(f"  Epochs:        {args.epochs}")
    print(f"  Image Size:    {args.imgsz}")
    print(f"  Batch Size:    {args.batch}")
    print(f"  Optimizer:     {args.optimizer}")
    print(f"  Initial LR:    {args.lr0}")
    print(f"  Patience:      {args.patience}")
    print(f"  Output:        {project_path / args.name}")
    
    model = YOLO(str(model_path))
    
    training_config = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "project": str(project_path),
        "name": args.name,
        "pretrained": args.pretrained,
        "patience": args.patience,
        "save": True,
        "save_period": 10,
        "plots": True,
        "val": True,
        "exist_ok": False,
        
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 5.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": args.degrees,
        "translate": 0.1,
        "scale": args.scale,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": args.mosaic,
        "mixup": args.mixup,
        "copy_paste": 0.1,
        "auto_augment": "randaugment",
        "erasing": 0.4,
        "close_mosaic": 15,
        
        "cos_lr": True,
        "amp": True,
        "multi_scale": True,
        "freeze": args.freeze,
        "dropout": 0.05,
        
        "conf": 0.001,
        "iou": 0.7,
        "max_det": 300,
        
        "verbose": True,
        "seed": 42,
        "deterministic": True,
    }
    
    print("\n" + "=" * 70)
    print("Starting training with deep optimizations...")
    print("=" * 70)
    
    try:
        results = model.train(**training_config)
        
        print("\n" + "=" * 70)
        print("Training completed successfully!")
        print("=" * 70)
        
        metrics = results.results_dict
        if metrics:
            print("\nFinal Metrics:")
            print(f"  mAP50:         {metrics.get('metrics/mAP50(B)', 0):.4f}")
            print(f"  mAP50-95:      {metrics.get('metrics/mAP50-95(B)', 0):.4f}")
            print(f"  Precision:     {metrics.get('metrics/precision(B)', 0):.4f}")
            print(f"  Recall:        {metrics.get('metrics/recall(B)', 0):.4f}")
        
        print(f"\nBest model saved to: {project_path / args.name / 'weights' / 'best.pt'}")
        
    except Exception as e:
        print(f"\nERROR: Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()