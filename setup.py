"""
TAGEye2025初始化脚本
用于设置项目环境，复制必要的文件
"""

import os
import sys
import shutil
from pathlib import Path


def create_directory_structure():
    """创建目录结构"""
    # 创建资源目录
    os.makedirs("resources/models", exist_ok=True)
    os.makedirs("resources/data", exist_ok=True)

    print("已创建目录结构")


def copy_orbbec_libs():
    """复制Orbbec库文件"""
    source_dir = "../TAGEye2024/orbbecLibs"
    target_dir = "orbbecLibs"

    if not os.path.exists(source_dir):
        print(f"错误：未找到源目录 {source_dir}")
        return False

    try:
        # 如果目标目录已存在，先删除
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)

        # 复制整个目录
        shutil.copytree(source_dir, target_dir)
        print(f"已复制奥比中光SDK库文件到 {target_dir}")
        return True
    except Exception as e:
        print(f"复制奥比中光SDK库文件失败: {e}")
        return False


def create_model_symlinks():
    """创建模型文件的符号链接"""
    model_sources = {
        "../TAGEye2024/yolov8/best.pt": "resources/models/best.pt",
        "../TAGEye2024/yolov8/round_table/best.pt": "resources/models/round_table.pt",
    }

    for source, target in model_sources.items():
        if not os.path.exists(source):
            print(f"警告：未找到模型文件 {source}")
            continue

        # 检查目标文件是否已存在，如存在则删除
        if os.path.exists(target):
            os.remove(target)

        # 创建链接或复制文件
        try:
            # 尝试创建符号链接
            os.symlink(os.path.abspath(source), target)
            print(f"已创建模型符号链接: {target} -> {source}")
        except (OSError, AttributeError):
            # 如果符号链接不支持，则复制文件
            shutil.copy2(source, target)
            print(f"已复制模型文件: {source} -> {target}")


def create_requirements_file():
    """创建依赖项文件"""
    requirements = [
        "PySide6>=6.4.0",
        "numpy>=1.20.0",
        "opencv-python>=4.5.0",
        "ultralytics>=8.0.0",
        "open3d>=0.16.0",
    ]

    with open("requirements.txt", "w") as f:
        f.write("\n".join(requirements))

    print("已创建requirements.txt文件")


def main():
    """主函数"""
    print("开始设置TAGEye2025项目环境...")

    # 创建目录结构
    create_directory_structure()

    # 复制Orbbec库文件
    copy_orbbec_libs()

    # 创建模型符号链接
    create_model_symlinks()

    # 创建依赖项文件
    create_requirements_file()

    print("\n设置完成！")
    print("请确保已安装所有依赖项：")
    print("  pip install -r requirements.txt")
    print("\n运行方式：")
    print("  python src/main.py")


if __name__ == "__main__":
    main()
