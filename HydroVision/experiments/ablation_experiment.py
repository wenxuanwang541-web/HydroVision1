import os
import subprocess
import sys
import time
from pathlib import Path
from argparse import ArgumentParser

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_experiment(exp_name, args_str):
    print(f"\n{'='*60}")
    print(f"Running experiment: {exp_name}")
    print(f"Arguments: {args_str}")
    print(f"{'='*60}")
    
    cmd = f"python training/train_improved_full.py {args_str}"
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
        "args": args_str,
        "exit_code": result.returncode,
        "elapsed_time": elapsed_time,
    }


def main():
    parser = ArgumentParser(description="Ablation experiments for YOLOv11 improvements")
    parser.add_argument("--epochs", type=int, default=50, help="Epochs per experiment")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--data", default="datasets/floating_objects/data.yaml", help="Dataset path")
    args = parser.parse_args()

    print("=" * 60)
    print("YOLOv11 Ablation Experiments")
    print("=" * 60)
    print(f"Dataset: {args.data}")
    print(f"Epochs per experiment: {args.epochs}")
    print(f"Batch size: {args.batch}")
    print("=" * 60)

    experiments = [
        {
            "name": "Baseline (YOLOv11s)",
            "args": f"--epochs {args.epochs} --batch {args.batch} --data {args.data} "
                    "--name yolo11_baseline --cbam False --siou False --soft-nms False",
        },
        {
            "name": "YOLOv11s + CBAM",
            "args": f"--epochs {args.epochs} --batch {args.batch} --data {args.data} "
                    "--name yolo11_cbam --cbam True --siou False --soft-nms False",
        },
        {
            "name": "YOLOv11s + SIoU",
            "args": f"--epochs {args.epochs} --batch {args.batch} --data {args.data} "
                    "--name yolo11_siou --cbam False --siou True --soft-nms False",
        },
        {
            "name": "YOLOv11s + Soft-NMS",
            "args": f"--epochs {args.epochs} --batch {args.batch} --data {args.data} "
                    "--name yolo11_softnms --cbam False --siou False --soft-nms True",
        },
        {
            "name": "YOLOv11s + CBAM + SIoU",
            "args": f"--epochs {args.epochs} --batch {args.batch} --data {args.data} "
                    "--name yolo11_cbam_siou --cbam True --siou True --soft-nms False",
        },
        {
            "name": "YOLOv11s + CBAM + Soft-NMS",
            "args": f"--epochs {args.epochs} --batch {args.batch} --data {args.data} "
                    "--name yolo11_cbam_softnms --cbam True --siou False --soft-nms True",
        },
        {
            "name": "YOLOv11s + SIoU + Soft-NMS",
            "args": f"--epochs {args.epochs} --batch {args.batch} --data {args.data} "
                    "--name yolo11_siou_softnms --cbam False --siou True --soft-nms True",
        },
        {
            "name": "YOLOv11s + CBAM + SIoU + Soft-NMS",
            "args": f"--epochs {args.epochs} --batch {args.batch} --data {args.data} "
                    "--name yolo11_full_improved --cbam True --siou True --soft-nms True",
        },
    ]

    results = []
    for exp in experiments:
        result = run_experiment(exp["name"], exp["args"])
        results.append(result)

    print("\n" + "=" * 60)
    print("Ablation Experiment Summary")
    print("=" * 60)
    print(f"{'Experiment':<40} {'Exit':<6} {'Time (s)':<10}")
    print("-" * 60)
    for result in results:
        print(f"{result['name']:<40} {result['exit_code']:<6} {result['elapsed_time']:<10.2f}")
    print("=" * 60)

    print("\nAfter experiments, evaluate using:")
    print("python evaluation/eval.py --weights runs/train/yolo11_baseline/weights/best.pt")
    print("python evaluation/eval.py --weights runs/train/yolo11_full_improved/weights/best.pt")


if __name__ == "__main__":
    main()