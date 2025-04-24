"""
YOLOv8目标检测模块
封装YOLOv8模型，提供目标检测和跟踪功能
"""

import time
import numpy as np
import cv2
import typing
from typing_extensions import Self

# 将 typing.Self 指向 typing_extensions.Self，避免 Plain typing.Self 错误
typing.Self = Self

try:
    from ultralytics import YOLO
except ImportError:
    print("警告: 无法导入ultralytics库，请确保已安装YOLOv8")


class DetectModel:
    """YOLOv8目标检测模型封装类"""

    def __init__(self, model_path):
        """
        初始化YOLOv8检测模型

        Args:
            model_path: 模型文件路径，支持.pt格式
        """
        try:
            self.model = YOLO(model_path)
            print(f"成功加载模型: {model_path}")
        except Exception as e:
            print(f"加载模型失败: {e}")
            self.model = None

        self.results = None
        self.time_cost = {"preprocess": 0, "inference": 0, "postprocess": 0}

    def predict(self, image):
        """
        使用YOLOv8模型进行预测

        Args:
            image: 输入图像，OpenCV格式(BGR)

        Returns:
            检测结果
        """
        if self.model is None:
            print("错误: 模型未正确加载，无法进行预测")
            return None

        try:
            t1 = time.time()
            self.results = self.model.predict(source=image, verbose=False)
            t2 = time.time()

            self.time_cost = {
                "preprocess": 0,  # YOLOv8不提供细分的时间信息
                "inference": (t2 - t1) * 1000,  # 转换为毫秒
                "postprocess": 0,
            }

            return self.results
        except Exception as e:
            print(f"预测过程中出错: {e}")
            return None

    def track(self, image, tracker="botsort.yaml"):
        """
        使用YOLOv8模型进行目标跟踪

        Args:
            image: 输入图像，OpenCV格式(BGR)
            tracker: 跟踪器类型，默认使用botsort

        Returns:
            跟踪结果
        """
        if self.model is None:
            print("错误: 模型未正确加载，无法进行跟踪")
            return None

        try:
            t1 = time.time()
            self.results = self.model.track(
                source=image, persist=True, tracker=tracker, verbose=False
            )
            t2 = time.time()

            self.time_cost = {
                "preprocess": 0,  # YOLOv8不提供细分的时间信息
                "inference": (t2 - t1) * 1000,  # 转换为毫秒
                "postprocess": 0,
            }

            return self.results
        except TypeError as e:
            # 处理 typing.Self 相关错误，降级为普通预测
            if "Plain typing.Self is not valid" in str(e):
                print(f"跟踪失败（{e}），降级为预测模式")
                return self.predict(image)
            else:
                print(f"跟踪过程中出错: {e}")
                return None
        except Exception as e:
            print(f"跟踪过程中出错: {e}")
            return None

    def get_predict_pic(self):
        """
        获取绘制了检测结果的图像

        Returns:
            绘制了检测结果的图像
        """
        if self.results is None:
            print("错误: 尚未进行预测，无法获取结果图像")
            return None

        try:
            return self.results[0].plot()
        except Exception as e:
            print(f"生成预测图像时出错: {e}")
            return None

    def get_predict_timecost(self):
        """
        获取预测耗时信息

        Returns:
            预测耗时信息，单位为毫秒
        """
        return self.time_cost
