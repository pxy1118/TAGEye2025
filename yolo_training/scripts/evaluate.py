"""
模型评估脚本
用于评估训练好的YOLOv8模型性能
"""

import os
import sys
import argparse
import yaml
import time
import numpy as np
import cv2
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


def evaluate_model(model_path, data_path, imgsz=640, batch=16, device=0):
    """
    评估模型性能

    Args:
        model_path: 模型路径
        data_path: 数据集配置文件路径
        imgsz: 图像尺寸
        batch: 批次大小
        device: 设备 (0, 0,1,2,3 or cpu)

    Returns:
        评估结果字典
    """
    try:
        # 加载模型
        model = YOLO(model_path)

        # 评估模型
        print(f"开始评估模型: {model_path}")
        results = model.val(data=data_path, imgsz=imgsz, batch=batch, device=device)

        # 打印结果
        metrics = results.box

        print("\n" + "=" * 50)
        print(f"模型评估结果:")
        print(f"  精确率 (P): {metrics.p:.4f}")
        print(f"  召回率 (R): {metrics.r:.4f}")
        print(f"  F1 分数: {metrics.f1:.4f}")
        print(f"  mAP@0.5: {metrics.map50:.4f}")
        print(f"  mAP@0.5:0.95: {metrics.map:.4f}")
        print("=" * 50 + "\n")

        return {
            "precision": metrics.p,
            "recall": metrics.r,
            "f1": metrics.f1,
            "map50": metrics.map50,
            "map": metrics.map,
        }
    except Exception as e:
        print(f"评估过程中出错: {e}")
        return None


def benchmark_model(model_path, test_dir, iterations=50, imgsz=640, device=0):
    """
    测试模型的推理速度

    Args:
        model_path: 模型路径
        test_dir: 测试图像目录
        iterations: 重复测试的次数
        imgsz: 图像尺寸
        device: 设备 (0, 0,1,2,3 or cpu)

    Returns:
        性能指标字典
    """
    try:
        # 加载模型
        model = YOLO(model_path)

        # 获取测试图像
        image_files = []
        for file in os.listdir(test_dir):
            if file.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                image_files.append(os.path.join(test_dir, file))

        if not image_files:
            print(f"错误: 在 {test_dir} 中找不到图像文件")
            return None

        # 随机选择一张图片
        test_image = cv2.imread(image_files[0])

        # 预热
        print("模型预热中...")
        for _ in range(10):
            model.predict(test_image, imgsz=imgsz, verbose=False)

        # 开始测试
        print(f"开始性能测试，迭代 {iterations} 次...")
        times = []
        for i in range(iterations):
            start_time = time.time()
            results = model.predict(test_image, imgsz=imgsz, verbose=False)
            elapsed = (time.time() - start_time) * 1000  # 转换为毫秒
            times.append(elapsed)
            sys.stdout.write(f"\r进度: {i+1}/{iterations}")
            sys.stdout.flush()

        # 计算统计数据
        avg_time = np.mean(times)
        std_time = np.std(times)
        min_time = np.min(times)
        max_time = np.max(times)
        fps = 1000 / avg_time

        print("\n" + "=" * 50)
        print(f"性能测试结果:")
        print(f"  平均推理时间: {avg_time:.2f}ms ± {std_time:.2f}ms")
        print(f"  最小推理时间: {min_time:.2f}ms")
        print(f"  最大推理时间: {max_time:.2f}ms")
        print(f"  帧率 (FPS): {fps:.2f}")
        print("=" * 50 + "\n")

        return {
            "avg_time": avg_time,
            "std_time": std_time,
            "min_time": min_time,
            "max_time": max_time,
            "fps": fps,
        }
    except Exception as e:
        print(f"性能测试过程中出错: {e}")
        return None


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="YOLOv8模型评估工具")
    parser.add_argument("--model", type=str, required=True, help="模型文件路径")
    parser.add_argument("--data", type=str, required=True, help="数据集配置文件路径")
    parser.add_argument(
        "--test-dir", type=str, default=None, help="测试图像目录，用于性能测试"
    )
    parser.add_argument("--imgsz", type=int, default=640, help="图像尺寸")
    parser.add_argument("--batch", type=int, default=16, help="批次大小")
    parser.add_argument(
        "--device", type=str, default="0", help="设备 (0, 0,1,2,3 or cpu)"
    )
    parser.add_argument("--benchmark", action="store_true", help="进行性能测试")
    parser.add_argument("--iterations", type=int, default=50, help="性能测试的迭代次数")

    args = parser.parse_args()

    # 评估模型准确性
    evaluate_model(args.model, args.data, args.imgsz, args.batch, args.device)

    # 性能测试
    if args.benchmark:
        if args.test_dir is None:
            print("警告: 未指定测试目录，将使用验证集进行性能测试")
            # 尝试从数据集配置中获取验证集路径
            try:
                with open(args.data, "r") as f:
                    data_config = yaml.safe_load(f)
                args.test_dir = os.path.join(data_config["path"], data_config["val"])
            except Exception as e:
                print(f"错误: 无法从数据集配置获取测试目录: {e}")
                return

        benchmark_model(
            args.model, args.test_dir, args.iterations, args.imgsz, args.device
        )


if __name__ == "__main__":
    main()
