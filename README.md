# TAGEye2025

TAGEye2025 是一个基于深度相机的视觉识别系统，用于 RoboCup 比赛。项目集成 Orbbec SDK 实现实时彩色与深度图像采集，使用 YOLOv8 模型进行目标检测并结合测量模块计算物体尺寸，采用 PySide6 构建跨平台图形界面。

## 目录结构

```
TAGEye2025/
├── src/                  # 核心代码
│   ├── camera/           # Orbbec 相机封装
│   ├── detection/        # 对象与桌面检测
│   ├── measurement/      # 尺寸测量
│   ├── communication/    # 裁判系统通信
│   └── ui_controllers/   # 界面控制器
├── ui/                   # Qt Designer .ui 文件及生成代码
├── config/               # JSON 配置文件
├── resources/            # 模型、示例数据、视频等
├── utils/                # 辅助工具（定时器、图像转换等）
├── docs/                 # 用户与开发文档
├── yolo_training/        # 数据准备、训练、评估、导出脚本
├── yolov8/               # 预训练权重与转换脚本
├── requirements.txt      # 依赖列表
└── setup.py              # 包信息与入口配置
```

## 特性

- 实时深度和彩色图像采集  
- Bolt（螺栓）与 washer（垫片）检测  
- 方形/圆形桌面检测与透视校正  
- 精确测量目标尺寸与位置  
- 与裁判系统自动通信  
- 模块化架构，易于扩展与测试  

## 快速开始

```bash
git clone <仓库地址>
cd TAGEye2025
pip install -r requirements.txt
python src/main.py
```

## 安装

1. 安装 Python 3.8+  
2. （可选）创建虚拟环境：  
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   venv\Scripts\activate     # Windows
   ```  
3. 安装依赖：  
   ```bash
   pip install -r requirements.txt
   ```

## 配置

编辑 `config/app_config.json`，主要参数：
- `model_path`：主检测模型路径  
- `round_table_model_path`：圆桌检测模型路径  
- `camera`：相机参数（曝光、分辨率等）  
- `detection`：检测阈值  
- `communication`：裁判系统地址与端口  
- `result_file_path`：检测结果保存路径  

## 使用

1. 启动程序：  
   ```bash
   python src/main.py
   ```  
2. 界面操作：  
   - 点击 **打开相机** 启动深度相机  
   - 选择 **方桌检测** 或 **圆桌检测**  
   - 查看实时检测与测量结果  
   - 结果自动保存并发送至裁判系统  

## 常见问题

- 相机无法打开  
  - 检查 Orbbec SDK 安装与 USB 连接  
- 检测不准确  
  - 校准相机；在不同光照下重新训练模型  
- 程序崩溃  
  - 查看 `Log/OrbbecSDK.log.txt` 获取日志  
  - 确保依赖正确安装，GPU 显存足够  

## 贡献

1. Fork 本仓库并创建分支  
2. 提交功能与测试  
3. 发起 Pull Request  

## 许可证

本项目基于 MIT 协议，详情见 [LICENSE](LICENSE) 文件。
