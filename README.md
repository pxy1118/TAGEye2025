# TAGEye2025

TAGEye2025是一个基于深度相机的视觉识别系统，用于RoboCup比赛。该项目使用奥比中光(Orbbec)深度相机和YOLOv8模型进行目标检测和测量。

## 项目结构

```
TAGEye2025/
├── src/                  # 源代码目录
│   ├── camera/           # 相机控制相关代码
│   ├── detection/        # 目标检测相关代码
│   ├── measurement/      # 测量功能相关代码
│   ├── communication/    # 通信相关代码
│   └── ui_controllers/   # UI控制器
├── ui/                   # UI设计文件
├── config/               # 配置文件
├── resources/            # 资源文件
│   ├── models/           # 模型文件
│   └── data/             # 数据文件
├── utils/                # 工具函数
└── docs/                 # 文档
```

## 功能模块

- **相机控制**：获取并处理深度相机的彩色图像和深度图像
- **目标检测**：使用YOLOv8模型检测图像中的螺栓和垫片
- **桌面检测**：识别方形桌面或圆形桌面，进行透视变换
- **测量功能**：测量目标的尺寸和位置
- **通信模块**：与裁判系统通信，发送检测结果
- **用户界面**：提供友好的用户界面，显示图像和检测结果

## 依赖

- Python 3.8+
- PySide6
- OpenCV
- NumPy
- YOLOv8 (ultralytics)
- Open3D

## 使用说明

1. 确保已安装所有依赖
2. 运行主程序：`python src/main.py`

## 配置文件

配置文件位于`config`目录中，可以修改相机参数、模型参数等设置。

## 模型文件

模型文件需要放置在`resources/models`目录中，程序会自动加载。