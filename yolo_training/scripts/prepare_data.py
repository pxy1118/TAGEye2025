"""
数据准备脚本
用于数据集划分、格式转换和预处理
"""

import os
import sys
import argparse
import shutil
import random
from pathlib import Path
import yaml
from tqdm import tqdm
import cv2

# 添加项目根目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(parent_dir)


def split_dataset(
    images_dir, labels_dir, output_dir, split_ratio=(0.8, 0.1, 0.1), seed=42
):
    """
    划分数据集为训练集、验证集和测试集

    Args:
        images_dir: 图像目录
        labels_dir: 标注目录
        output_dir: 输出目录
        split_ratio: 训练集、验证集、测试集的比例
        seed: 随机种子

    Returns:
        数据集配置字典
    """
    random.seed(seed)

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 创建子目录
    train_img_dir = os.path.join(output_dir, "images", "train")
    val_img_dir = os.path.join(output_dir, "images", "val")
    test_img_dir = os.path.join(output_dir, "images", "test")
    train_label_dir = os.path.join(output_dir, "labels", "train")
    val_label_dir = os.path.join(output_dir, "labels", "val")
    test_label_dir = os.path.join(output_dir, "labels", "test")

    for dir_path in [
        train_img_dir,
        val_img_dir,
        test_img_dir,
        train_label_dir,
        val_label_dir,
        test_label_dir,
    ]:
        os.makedirs(dir_path, exist_ok=True)

    # 获取所有图像文件
    image_files = [
        f
        for f in os.listdir(images_dir)
        if f.endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ]

    # 随机打乱
    random.shuffle(image_files)

    # 计算分割点
    train_end = int(len(image_files) * split_ratio[0])
    val_end = train_end + int(len(image_files) * split_ratio[1])

    # 划分数据集
    train_files = image_files[:train_end]
    val_files = image_files[train_end:val_end]
    test_files = image_files[val_end:]

    # 复制文件
    def copy_files(file_list, img_src_dir, label_src_dir, img_dst_dir, label_dst_dir):
        copied_count = 0
        for img_file in tqdm(file_list, desc=f"复制到 {os.path.basename(img_dst_dir)}"):
            # 图像文件
            src_img_path = os.path.join(img_src_dir, img_file)
            dst_img_path = os.path.join(img_dst_dir, img_file)
            shutil.copy2(src_img_path, dst_img_path)

            # 标注文件（去掉扩展名，加上.txt）
            label_file = os.path.splitext(img_file)[0] + ".txt"
            src_label_path = os.path.join(label_src_dir, label_file)
            if os.path.exists(src_label_path):
                dst_label_path = os.path.join(label_dst_dir, label_file)
                shutil.copy2(src_label_path, dst_label_path)
                copied_count += 1

        return copied_count

    train_copied = copy_files(
        train_files, images_dir, labels_dir, train_img_dir, train_label_dir
    )
    val_copied = copy_files(
        val_files, images_dir, labels_dir, val_img_dir, val_label_dir
    )
    test_copied = copy_files(
        test_files, images_dir, labels_dir, test_img_dir, test_label_dir
    )

    print(f"数据集划分完成:")
    print(f"  训练集: {len(train_files)} 图像, {train_copied} 标注")
    print(f"  验证集: {len(val_files)} 图像, {val_copied} 标注")
    print(f"  测试集: {len(test_files)} 图像, {test_copied} 标注")

    # 创建数据集配置
    dataset_config = {
        "path": output_dir,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {},
    }

    return dataset_config


def scan_classes(labels_dir):
    """
    扫描标注文件中的类别

    Args:
        labels_dir: 标注目录

    Returns:
        类别列表
    """
    class_ids = set()

    for label_file in os.listdir(labels_dir):
        if not label_file.endswith(".txt"):
            continue

        label_path = os.path.join(labels_dir, label_file)
        try:
            with open(label_path, "r") as f:
                for line in f:
                    if line.strip():
                        class_id = int(line.strip().split()[0])
                        class_ids.add(class_id)
        except Exception as e:
            print(f"读取文件 {label_file} 时出错: {e}")

    return sorted(list(class_ids))


def create_dataset_config(output_dir, class_names=None, class_ids=None):
    """
    创建数据集配置文件

    Args:
        output_dir: 数据集目录
        class_names: 类别名称列表
        class_ids: 类别ID列表
    """
    # 扫描标签目录中的类别
    if class_ids is None:
        labels_dir = os.path.join(output_dir, "labels", "train")
        if os.path.exists(labels_dir):
            class_ids = scan_classes(labels_dir)
        else:
            class_ids = []

    # 如果没有提供类别名称，使用默认名称
    if class_names is None:
        class_names = [f"class{i}" for i in class_ids]

    # 确保类别名称和ID数量一致
    if len(class_names) < len(class_ids):
        class_names.extend([f"class{i}" for i in class_ids[len(class_names) :]])

    # 创建配置
    config = {
        "path": output_dir,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in zip(class_ids, class_names)},
    }

    # 写入配置文件
    config_path = os.path.join(output_dir, "dataset.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, sort_keys=False)

    print(f"数据集配置文件已保存到: {config_path}")
    print(f"类别信息: {config['names']}")

    return config_path


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="数据集准备工具")
    parser.add_argument("--images", type=str, required=True, help="图像目录路径")
    parser.add_argument("--labels", type=str, required=True, help="标注目录路径")
    parser.add_argument("--output", type=str, required=True, help="输出数据集目录")
    parser.add_argument(
        "--split",
        type=str,
        default="0.8,0.1,0.1",
        help="训练集、验证集、测试集的比例，用逗号分隔",
    )
    parser.add_argument(
        "--classes", type=str, default=None, help="类别名称，用逗号分隔"
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")

    args = parser.parse_args()

    # 解析分割比例
    split_ratio = [float(x) for x in args.split.split(",")]
    if len(split_ratio) != 3 or sum(split_ratio) != 1.0:
        print("错误: 分割比例必须是三个和为1.0的数字")
        return

    # 解析类别名称
    class_names = None
    if args.classes:
        class_names = [name.strip() for name in args.classes.split(",")]

    # 划分数据集
    print(f"开始划分数据集...")
    split_dataset(args.images, args.labels, args.output, split_ratio, args.seed)

    # 创建数据集配置文件
    create_dataset_config(args.output, class_names)

    print("数据集准备完成!")


if __name__ == "__main__":
    main()
