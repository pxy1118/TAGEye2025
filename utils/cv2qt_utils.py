"""
OpenCV与Qt图像转换工具
提供在OpenCV和PySide6之间转换图像的功能
"""

import cv2
import numpy as np
from PySide6.QtWidgets import QLabel
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtCore import QSize, Qt


def bgr2rgb(bgr_image):
    """
    将BGR图像转换为RGB图像

    Args:
        bgr_image: BGR格式的图像

    Returns:
        RGB格式的图像
    """
    return cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)


def show_pic_in_label(label: QLabel, frame: np.ndarray):
    """
    将OpenCV图像显示在QLabel上

    Args:
        label: 用于显示图像的QLabel对象
        frame: OpenCV格式的图像(ndarray)
    """
    if frame is None:
        return

    # 确保图像是BGR格式，并转换为RGB
    if len(frame.shape) == 3 and frame.shape[2] == 3:
        frame = bgr2rgb(frame)

    # 获取QLabel尺寸
    label_size = label.size()

    # 创建QImage
    height, width = frame.shape[:2]
    bytes_per_line = width * 3 if len(frame.shape) == 3 else width
    q_image = QImage(
        frame.data,
        width,
        height,
        bytes_per_line,
        QImage.Format_RGB888 if len(frame.shape) == 3 else QImage.Format_Grayscale8,
    )

    # 缩放图像以适应QLabel
    pixmap = QPixmap.fromImage(q_image)
    pixmap = pixmap.scaled(label_size, Qt.KeepAspectRatio)

    # 在QLabel上显示图像
    label.setPixmap(pixmap)
