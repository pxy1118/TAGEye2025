"""
YOLO模型训练脚本
"""

import os
import sys
import argparse
import yaml
from pathlib import Path

# 添加项目根目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(parent_dir)

try:
    from ultralytics import YOLO
except ImportError:
    print("错误: 请先安装ultralytics库")
    print("pip install ultralytics")
    sys.exit(1)


def load_config(config_path):
    """
    加载配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典
    """
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        print(f"加载配置文件失败: {e}")
        return None


def train(config_path, data_path=None):
    """
    训练模型

    Args:
        config_path: 配置文件路径
        data_path: 数据集配置文件路径，优先级高于配置文件中的data参数
    """
    # 加载配置
    config = load_config(config_path)
    if config is None:
        return

    # 如果提供了数据集路径，覆盖配置文件中的设置
    if data_path:
        config["data"] = data_path

    # 检查必要参数
    if config.get("data") is None:
        print("错误: 未指定数据集配置文件路径")
        return

    # 确保输出目录存在
    os.makedirs(
        os.path.dirname(os.path.join(parent_dir, config.get("project", "runs/train"))),
        exist_ok=True,
    )

    # 训练参数
    model_path = config.pop("model")

    # 模型路径处理
    if not os.path.exists(model_path) and not model_path.startswith("yolov8"):
        # 尝试在yolov8目录下查找模型
        possible_path = os.path.join(parent_dir, "yolov8", model_path)
        if os.path.exists(possible_path):
            model_path = possible_path

    # 加载模型
    model = YOLO(model_path)

    # 开始训练
    print(f"开始训练，配置: {config_path}")
    model.train(**config)

    print(
        f"训练完成，模型已保存到 {config.get('project', 'runs/train')}/{config.get('name', 'exp')}"
    )


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="YOLO模型训练脚本")
    parser.add_argument(
        "--config", type=str, default="../configs/default.yaml", help="训练配置文件路径"
    )
    parser.add_argument("--data", type=str, default=None, help="数据集配置文件路径")
    args = parser.parse_args()

    train(args.config, args.data)


if __name__ == "__main__":
    main()
