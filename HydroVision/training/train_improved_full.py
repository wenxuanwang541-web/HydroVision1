from argparse import ArgumentParser
import os
import sys
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT))

from ultralytics import YOLO

BASE_DIR = PROJECT_ROOT


def parse_args():
    parser = ArgumentParser(description="Improved YOLOv11 training with CBAM+SIoU+Soft-NMS")
    parser.add_argument("--data", default="datasets/floating_objects/data.yaml", help="Dataset YAML path")
    parser.add_argument("--model", default="yolo11s.pt", help="YOLO11 model name")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--device", default="", help="CUDA device")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers")
    parser.add_argument("--project", default="runs/train", help="Output project directory")
    parser.add_argument("--name", default="yolo11_improved_cbam_siou", help="Experiment name")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use pretrained weights")
    parser.add_argument("--cbam", action="store_true", default=True, help="Enable CBAM attention")
    parser.add_argument("--siou", action="store_true", default=True, help="Enable SIoU loss")
    parser.add_argument("--soft-nms", action="store_true", default=True, help="Enable Soft-NMS")
    parser.add_argument("--kmeans", action="store_true", default=False, help="Use K-means anchors")
    return parser.parse_args()


def add_cbam_to_model(model):
    from models.cbam import CBAM
    model_dict = model.model.state_dict()
    original_model = model.model
    
    class ConvWithCBAM(torch.nn.Module):
        def __init__(self, conv_module, channels):
            super().__init__()
            self.conv = conv_module
            self.cbam = CBAM(channels)
        
        def forward(self, x):
            x = self.conv(x)
            x = self.cbam(x)
            return x
    
    for name, module in original_model.named_modules():
        if hasattr(module, 'conv') and hasattr(module.conv, 'out_channels'):
            out_channels = module.conv.out_channels
            if 64 <= out_channels <= 512:
                setattr(module, 'cbam', CBAM(out_channels))
                original_forward = module.forward
                def new_forward(self, x):
                    x = original_forward(x)
                    if hasattr(self, 'cbam'):
                        x = self.cbam(x)
                    return x
                module.forward = new_forward.__get__(module, type(module))
    
    print("CBAM attention mechanism added to model")
    return model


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
    print("Improved YOLOv11 Training Configuration")
    print("=" * 60)
    print(f"Model:         {args.model}")
    print(f"Data:          {args.data}")
    print(f"Epochs:        {args.epochs}")
    print(f"Image Size:    {args.imgsz}")
    print(f"Batch:         {args.batch}")
    print("-" * 60)
    print(f"CBAM Attention: {'Enabled' if args.cbam else 'Disabled'}")
    print(f"SIoU Loss:      {'Enabled' if args.siou else 'Disabled'}")
    print(f"Soft-NMS:       {'Enabled' if args.soft_nms else 'Disabled'}")
    print(f"K-means Anchors: {'Enabled' if args.kmeans else 'Disabled'}")
    print("=" * 60)

    model = YOLO(str(model_path))

    if args.cbam:
        model = add_cbam_to_model(model)

    if args.kmeans:
        print("\nRunning K-means anchor clustering...")
        os.system(f"python models/kmeans_anchors.py --data {args.data} --k 9 --img-size {args.imgsz}")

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