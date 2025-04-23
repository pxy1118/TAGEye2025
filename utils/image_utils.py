"""
图像处理工具函数
提供图像缩放、绘图等功能
"""

import cv2
import numpy as np


def resize_image_by_scale(image, scale):
    """
    按比例缩放图像

    Args:
        image: 输入图像
        scale: 缩放比例

    Returns:
        缩放后的图像
    """
    height, width = image.shape[:2]
    new_height = int(height * scale)
    new_width = int(width * scale)
    return cv2.resize(image, (new_width, new_height))


def draw_box_by_xyxy(image, xyxy, color=(0, 255, 0), thickness=2):
    """
    在图像上绘制边界框

    Args:
        image: 输入图像
        xyxy: 边界框坐标 [x1, y1, x2, y2]
        color: 边界框颜色，默认为绿色
        thickness: 边界框线宽

    Returns:
        绘制边界框后的图像
    """
    x1, y1, x2, y2 = [int(v) for v in xyxy]
    return cv2.rectangle(image.copy(), (x1, y1), (x2, y2), color, thickness)
