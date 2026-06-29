# HydroVision YOLO11 水面漂浮物检测

本项目使用 Ultralytics YOLO11 完成水面漂浮物目标检测，包含数据集目录、训练、评估、推理、模型导出和 Flask 可视化演示。

## 1. 环境安装

```powershell
pip install -r requirements.txt
```

如果你使用 GPU，请先安装匹配 CUDA 的 PyTorch，再安装本项目依赖。

## 2. 数据目录

数据集采用 YOLO 标注格式：

```text
datasets/floating_objects/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
  data.yaml
```

每张图片对应一个同名 `.txt` 标注文件。标注行格式：

```text
class_id x_center y_center width height
```

坐标必须是 0 到 1 之间的归一化值。

类别编号：

```text
0 plastic_waste
1 branches_leaves
2 domestic_waste
3 aquatic_weeds
4 industrial_waste
5 unknown_float
```

## 3. 数据划分

如果你有一个原始图片目录和一个原始 YOLO 标签目录，可以运行：

```powershell
python scripts/split_dataset.py --images path\to\images --labels path\to\labels
```

默认比例为训练集 70%、验证集 20%、测试集 10%。

如果图片名称是 `000001` 到 `002400`，推荐使用固定顺序划分：

```powershell
python scripts/split_by_sequence.py --images path\to\images --labels path\to\labels
```

默认划分：

```text
000001-001680 -> train
001681-002160 -> val
002161-002400 -> test
```

图片可以是 `.jpg`、`.jpeg`、`.png`、`.bmp` 或 `.webp`，标签必须是同名 `.txt`，例如 `000001.jpg` 对应 `000001.txt`。

## 4. 训练

```powershell
python train.py --model yolo11s.pt --epochs 100 --imgsz 640 --batch 16
```

训练完成后，最佳模型通常在：

```text
runs/train/yolo11_floating_objects/weights/best.pt
```

把它复制到：

```text
weights/best.pt
```

## 5. 评估

```powershell
python eval.py --weights weights/best.pt --split test
```

脚本会输出 Precision、Recall、F1、mAP50、mAP50-95。

## 6. 推理

```powershell
python predict.py --weights weights/best.pt --source path\to\image_or_folder
```

检测结果会保存到 `runs/predict/exp`。

## 7. 导出 ONNX

```powershell
python export.py --weights weights/best.pt --format onnx
```

## 8. Flask 可视化演示

先确保存在：

```text
weights/best.pt
```

然后运行：

```powershell
python app.py
```

浏览器打开：

```text
http://127.0.0.1:5000
```
