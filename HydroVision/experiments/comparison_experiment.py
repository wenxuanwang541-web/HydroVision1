import os
import subprocess
import time
from pathlib import Path
from argparse import ArgumentParser


def run_yolo_train(model_name, exp_name, epochs, batch, data_path):
    print(f"\n{'='*60}")
    print(f"Running experiment: {exp_name}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")
    
    cmd = (
        f"python -m ultralytics train "
        f"model={model_name}.pt "
        f"data={data_path} "
        f"epochs={epochs} "
        f"batch={batch} "
        f"project=runs/train "
        f"name={exp_name} "
        f"imgsz=640 "
        f"patience=20 "
        f"save_period=10 "
        f"cos_lr=True "
        f"amp=True "
        f"optimizer=AdamW "
        f"lr0=0.001 "
        f"mosaic=1.0 "
        f"mixup=0.2 "
        f"copy_paste=0.15 "
        f"auto_augment=randaugment "
        f"erasing=0.4 "
        f"multi_scale=True "
    )
    
    print(f"Command: {cmd}")
    
    start_time = time.time()
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    elapsed_time = time.time() - start_time
    
    print(f"Exit code: {result.returncode}")
    if result.stdout:
        print(f"STDOUT (last 500 chars):")
        print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
    if result.stderr:
        print(f"STDERR (last 500 chars):")
        print(result.stderr[-500:] if len(result.stderr) > 500 else result.stderr)
    print(f"Elapsed time: {elapsed_time:.2f} seconds")
    
    return {
        "name": exp_name,
        "model": model_name,
        "exit_code": result.returncode,
        "elapsed_time": elapsed_time,
    }


def main():
    parser = ArgumentParser(description="Horizontal comparison of YOLO models")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per experiment")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--data", default="datasets/floating_objects/data.yaml", help="Dataset path")
    parser.add_argument("--models", nargs="+", default=["yolov8s", "yolov9s", "yolov10s", "yolo11s"], 
                        help="Models to compare")
    args = parser.parse_args()

    print("=" * 60)
    print("YOLO Horizontal Comparison Experiments")
    print("=" * 60)
    print(f"Dataset: {args.data}")
    print(f"Epochs per experiment: {args.epochs}")
    print(f"Batch size: {args.batch}")
    print(f"Models: {', '.join(args.models)}")
    print("=" * 60)

    experiments = []
    for model_name in args.models:
        exp_name = f"{model_name}_baseline"
        experiments.append({
            "model": model_name,
            "exp_name": exp_name,
        })

    results = []
    for exp in experiments:
        result = run_yolo_train(exp["model"], exp["exp_name"], args.epochs, args.batch, args.data)
        results.append(result)

    print("\n" + "=" * 60)
    print("Horizontal Comparison Summary")
    print("=" * 60)
    print(f"{'Model':<20} {'Experiment':<25} {'Exit':<6} {'Time (s)':<10}")
    print("-" * 60)
    for result in results:
        print(f"{result['model']:<20} {result['name']:<25} {result['exit_code']:<6} {result['elapsed_time']:<10.2f}")
    print("=" * 60)

    print("\nAfter experiments, evaluate all models:")
    for result in results:
        weights_path = f"runs/train/{result['name']}/weights/best.pt"
        print(f"python evaluation/eval.py --weights {weights_path}")
    
    print("\nCompare with improved YOLOv11:")
    print("python evaluation/eval.py --weights runs/train/yolo11_full_improved/weights/best.pt")


if __name__ == "__main__":
    main()