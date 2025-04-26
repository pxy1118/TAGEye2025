"""
模型导出转换脚本
用于将YOLOv8模型导出为不同格式（ONNX、TensorRT等）
"""

import os
import sys
import argparse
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


def export_model(
    model_path, format="onnx", imgsz=640, half=False, simplify=True, workspace=4
):
    """
    导出模型到指定格式

    Args:
        model_path: 模型文件路径
        format: 导出格式, 可选值: torchscript, onnx, openvino, engine, coreml, saved_model,
                pb, tflite, edgetpu, tfjs, paddle, ncnn
        imgsz: 图像尺寸
        half: 是否使用FP16精度
        simplify: 是否简化模型
        workspace: TensorRT工作空间大小(GB)

    Returns:
        导出的模型路径
    """
    try:
        # 加载模型
        model = YOLO(model_path)

        # 检查格式是否支持
        valid_formats = [
            "torchscript",
            "onnx",
            "openvino",
            "engine",
            "coreml",
            "saved_model",
            "pb",
            "tflite",
            "edgetpu",
            "tfjs",
            "paddle",
            "ncnn",
        ]
        if format not in valid_formats:
            print(
                f"错误: 不支持的导出格式 '{format}', 可选值: {', '.join(valid_formats)}"
            )
            return None

        # 导出模型
        print(f"开始导出模型为 {format} 格式...")
        path = model.export(
            format=format,
            imgsz=imgsz,
            half=half,
            simplify=simplify,
            workspace=workspace,
            verbose=True,
        )

        print(f"模型导出成功: {path}")
        return path
    except Exception as e:
        print(f"导出模型时出错: {e}")
        return None


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="YOLOv8模型导出工具")
    parser.add_argument("--model", type=str, required=True, help="模型文件路径")
    parser.add_argument(
        "--format",
        type=str,
        default="onnx",
        help="导出格式, 可选值: torchscript, onnx, openvino, engine, coreml, saved_model, pb, tflite, edgetpu, tfjs, paddle, ncnn",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="图像尺寸")
    parser.add_argument("--half", action="store_true", help="使用FP16精度")
    parser.add_argument("--no-simplify", action="store_true", help="不简化模型")
    parser.add_argument(
        "--workspace", type=int, default=4, help="TensorRT工作空间大小(GB)"
    )

    args = parser.parse_args()

    export_model(
        args.model,
        args.format,
        args.imgsz,
        args.half,
        not args.no_simplify,
        args.workspace,
    )


if __name__ == "__main__":
    main()
