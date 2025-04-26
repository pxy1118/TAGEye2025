# TAGEye2025 YOLO训练子项目

本子项目提供了完整的YOLO模型训练、评估和导出工作流程，帮助您轻松训练和部署自定义目标检测模型。

## 项目结构

```
yolo_training/
├── configs/               # 配置文件目录
│   ├── default.yaml       # 默认训练配置
│   └── dataset_example.yaml  # 数据集配置示例
├── data/                  # 数据集存放目录
├── models/                # 训练模型保存目录
├── notebooks/             # Jupyter笔记本目录
└── scripts/               # 脚本目录
    ├── prepare_data.py    # 数据准备脚本
    ├── train.py           # 训练脚本
    ├── evaluate.py        # 评估脚本
    └── export_model.py    # 模型导出脚本
```

## 快速开始

### 1. 准备数据集

准备好您的图像和标注后，使用prepare_data.py脚本整理数据集：

```bash
cd yolo_training/scripts
python prepare_data.py --images /path/to/images --labels /path/to/labels --output ../data/my_dataset --classes "类别1,类别2,类别3"
```

这将会创建一个标准的YOLO数据集结构，并生成dataset.yaml配置文件。

### 2. 训练模型

配置好训练参数，然后使用train.py脚本进行训练：

```bash
cd yolo_training/scripts
python train.py --config ../configs/default.yaml --data ../data/my_dataset/dataset.yaml
```

训练过程会自动保存模型和日志。

### 3. 评估模型

训练完成后，使用evaluate.py脚本评估模型性能：

```bash
cd yolo_training/scripts
python evaluate.py --model runs/train/exp/weights/best.pt --data ../data/my_dataset/dataset.yaml
```

此外，也可以进行性能测试：

```bash
cd yolo_training/scripts
python evaluate.py --model runs/train/exp/weights/best.pt --data ../data/my_dataset/dataset.yaml --benchmark --test-dir ../data/my_dataset/images/test
```

### 4. 导出模型

训练完成后，使用export_model.py脚本将模型导出为不同格式：

```bash
cd yolo_training/scripts
# 导出为ONNX格式
python export_model.py --model runs/train/exp/weights/best.pt --format onnx --imgsz 640

# 导出为TensorRT引擎
python export_model.py --model runs/train/exp/weights/best.pt --format engine --half --imgsz 640
```

## 高级用法

### 自定义训练配置

复制并修改configs目录中的default.yaml文件，可以自定义训练参数：

```yaml
# 示例：使用大尺寸图像和更多epoch的配置
task: detect
mode: train
epochs: 200  # 增加训练轮数
batch: 8     # 减小batch size以适应大尺寸图像
imgsz: 1280  # 增大图像尺寸
model: yolov8l.pt  # 使用更大的模型
```

### 在项目中使用训练好的模型

训练完成后，可以将模型复制到主项目的yolov8目录，然后在代码中使用：

```python
from src.detection.detect_model import DetectModel

# 初始化模型
model = DetectModel("yolov8/best.pt")

# 预测
results = model.predict(image)
```

## 注意事项

1. 确保已安装ultralytics库：`pip install ultralytics`
2. 训练需要GPU支持，建议使用CUDA环境
3. 大尺寸模型和图像需要更多GPU显存
4. 导出为TensorRT格式需要安装对应版本的TensorRT

## 常见问题排解

### Q: 训练过程中内存不足

A: 尝试减小batch size或图像尺寸

### Q: 模型精度不够

A: 尝试以下方法：
- 增加训练数据
- 使用更大的基础模型（如yolov8l.pt替代yolov8n.pt）
- 增加训练轮数
- 调整学习率和优化器参数

### Q: 模型导出失败

A: 确认已安装所需的依赖库，对于TensorRT导出，需要安装匹配的TensorRT版本。