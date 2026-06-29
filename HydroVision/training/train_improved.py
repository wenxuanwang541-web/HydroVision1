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
    parser = ArgumentParser(description="Train YOLO11 model with improved parameters for better accuracy.")
    parser.add_argument("--data", default="datasets/floating_objects/data.yaml", help="Dataset YAML path.")
    parser.add_argument("--model", default="yolo11m.pt", help="YOLO11 model name or checkpoint path.")
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size. Use -1 for auto batch.")
    parser.add_argument("--device", default="", help="CUDA device, for example 0, or cpu. Empty means auto.")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers.")
    parser.add_argument("--project", default="runs/train", help="Output project directory.")
    parser.add_argument("--name", default="yolo11_floating_objects_improved", help="Experiment name.")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use pretrained weights.")
    parser.add_argument("--optimizer", default="AdamW", choices=["SGD", "Adam", "AdamW"], help="Optimizer type.")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate.")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate fraction.")
    parser.add_argument("--mixup", type=float, default=0.15, help="Mixup augmentation probability.")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability.")
    parser.add_argument("--degrees", type=float, default=10.0, help="Rotation augmentation degrees.")
    parser.add_argument("--scale", type=float, default=0.5, help="Scale augmentation range.")
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience.")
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

    print(f"开始训练模型: {args.model}")
    print(f"数据集: {data_path}")
    print(f"训练轮数: {args.epochs}")
    print(f"优化器: {args.optimizer}")
    print(f"初始学习率: {args.lr0}")

    model = YOLO(str(model_path))
    
    # 训练配置
    training_config = {
        # 基本参数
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
        "plots": True,
        "val": True,
        
        # 优化器参数
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        
        # 损失函数权重
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        
        # 数据增强参数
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
        "copy_paste": 0.0,
        "auto_augment": "randaugment",
        "erasing": 0.4,
        
        # 训练策略
        "cos_lr": True,
        "close_mosaic": 10,
        "amp": True,
        
        # 其他参数
        "overlap_mask": True,
        "mask_ratio": 4,
        "dropout": 0.0,
    }
    
    print("开始训练...")
    model.train(**training_config)
    print("训练完成!")
    print(f"模型保存在: {project_path / args.name / 'weights'}")


if __name__ == "__main__":
    main()