"""
桌面检测模块
提供方形桌面和圆形桌面的检测功能，计算透视变换矩阵
"""

import cv2
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "../../"))
from utils.custom_timer import CustomTimer
from utils.image_utils import resize_image_by_scale


# 透视变换的目标尺寸
TABLE_SIZE = 1000  # 像素单位

# 透视变换目标点（正方形区域）
DST_POINTS = np.float32(
    [
        [0, 0],  # 左上
        [TABLE_SIZE, 0],  # 右上
        [TABLE_SIZE, TABLE_SIZE],  # 右下
        [0, TABLE_SIZE],  # 左下
    ]
)


class TableDetector:
    """桌面检测类，提供方形和圆形桌面的检测功能"""

    def __init__(self, debug=False):
        """
        初始化桌面检测器

        Args:
            debug: 是否开启调试模式，开启后会显示调试信息和图像
        """
        self.debug = debug

    def find_square_table(self, image, pcd=None):
        """
        检测方形桌面

        Args:
            image: 输入图像
            pcd: 点云数据（可选）

        Returns:
            成功标志，桌面角点坐标字典，透视变换矩阵
        """
        with CustomTimer("方形桌面检测"):
            # 图像预处理
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)

            # 边缘检测
            edges = cv2.Canny(blurred, 50, 150)

            # 查找轮廓
            contours, _ = cv2.findContours(
                edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            # 如果未找到轮廓，返回失败
            if not contours:
                print("未找到任何轮廓")
                return False, None, None

            # 按轮廓面积排序（从大到小）
            contours = sorted(contours, key=cv2.contourArea, reverse=True)

            # 查找四边形轮廓
            table_corners = {}
            perspective_matrix = None

            for contour in contours[:10]:  # 只检查最大的10个轮廓
                # 轮廓近似
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)

                # 寻找四个顶点的轮廓（方形桌面）
                if len(approx) == 4:
                    # 确保轮廓是凸的
                    if cv2.isContourConvex(approx):
                        # 计算轮廓面积
                        area = cv2.contourArea(approx)

                        # 过滤太小的轮廓
                        if area < image.shape[0] * image.shape[1] * 0.1:
                            continue

                        # 按顺时针排序点
                        pts = np.float32([p[0] for p in approx])
                        rect = self._order_points(pts)

                        # 提取角点
                        table_corners = {
                            "top_left": rect[0],  # 左上
                            "top_right": rect[1],  # 右上
                            "bottom_right": rect[2],  # 右下
                            "bottom_left": rect[3],  # 左下
                        }

                        # 计算透视变换矩阵
                        src_points = np.float32(
                            [
                                table_corners["top_left"],
                                table_corners["top_right"],
                                table_corners["bottom_right"],
                                table_corners["bottom_left"],
                            ]
                        )

                        perspective_matrix = cv2.getPerspectiveTransform(
                            src_points, DST_POINTS
                        )

                        # 找到可能的方形桌面后退出
                        break

            # 如果未找到合适的四边形，返回失败
            if not table_corners:
                print("未找到合适的方形桌面")
                return False, None, None

            # 调试：显示检测结果
            if self.debug:
                debug_image = image.copy()
                for name, point in table_corners.items():
                    cv2.circle(
                        debug_image, tuple(point.astype(int)), 5, (0, 0, 255), -1
                    )
                    cv2.putText(
                        debug_image,
                        name,
                        tuple(point.astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 255),
                        2,
                    )

                debug_image = resize_image_by_scale(debug_image, 0.5)
                cv2.imshow("方形桌面检测", debug_image)
                cv2.waitKey(1)

            return True, table_corners, perspective_matrix

    def find_round_table(self, image, round_table_model=None):
        """
        检测圆形桌面
        使用模型辅助检测或传统图像处理方法

        Args:
            image: 输入图像
            round_table_model: 圆形桌面检测模型（可选）

        Returns:
            成功标志，圆形桌面中心和轴点坐标字典，透视变换矩阵
        """
        with CustomTimer("圆形桌面检测"):
            # 如果提供了模型，使用模型辅助检测
            if round_table_model is not None:
                return self._find_round_table_with_model(image, round_table_model)
            else:
                # 使用传统图像处理方法
                return self._find_round_table_traditional(image)

    def _find_round_table_traditional(self, image):
        """
        使用传统图像处理方法检测圆形桌面

        Args:
            image: 输入图像

        Returns:
            成功标志，圆形桌面中心和轴点坐标字典，透视变换矩阵
        """
        # 图像预处理
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 霍夫圆检测
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=300,
            param1=50,
            param2=30,
            minRadius=100,
            maxRadius=300,
        )

        if circles is None:
            print("未检测到圆形")
            return False, None, None

        # 获取最佳圆
        circles = np.uint16(np.around(circles))
        best_circle = circles[0, 0]  # 取第一个检测到的圆

        # 提取圆心和半径
        center_x, center_y, radius = best_circle

        # 计算椭圆的主轴和次轴
        # 这里简化处理，假设圆是水平放置的
        table_axis = {
            "center": np.array([center_x, center_y]),
            "top": np.array([center_x, center_y - radius]),
            "right": np.array([center_x + radius, center_y]),
            "bottom": np.array([center_x, center_y + radius]),
            "left": np.array([center_x - radius, center_y]),
        }

        # 计算透视变换矩阵
        # 将圆映射到正方形
        src_points = np.float32(
            [
                table_axis["top"],  # 上
                table_axis["right"],  # 右
                table_axis["bottom"],  # 下
                table_axis["left"],  # 左
            ]
        )

        perspective_matrix = cv2.getPerspectiveTransform(src_points, DST_POINTS)

        # 调试：显示检测结果
        if self.debug:
            debug_image = image.copy()
            cv2.circle(debug_image, (center_x, center_y), radius, (0, 255, 0), 2)
            for name, point in table_axis.items():
                cv2.circle(debug_image, tuple(point.astype(int)), 5, (0, 0, 255), -1)
                cv2.putText(
                    debug_image,
                    name,
                    tuple(point.astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2,
                )

            debug_image = resize_image_by_scale(debug_image, 0.5)
            cv2.imshow("圆形桌面检测", debug_image)
            cv2.waitKey(1)

        return True, table_axis, perspective_matrix

    def _find_round_table_with_model(self, image, model):
        """
        使用预训练模型检测圆形桌面

        Args:
            image: 输入图像
            model: 圆形桌面检测模型

        Returns:
            成功标志，圆形桌面中心和轴点坐标字典，透视变换矩阵
        """
        try:
            # 使用模型进行预测
            results = model.predict(image)

            if not results or len(results) == 0:
                print("模型未检测到圆形桌面")
                return False, None, None

            # 获取检测结果
            boxes = results[0].boxes

            if len(boxes.xyxy) == 0:
                print("模型未检测到边界框")
                return False, None, None

            # 获取边界框坐标（取第一个）
            x1, y1, x2, y2 = boxes.xyxy[0].cpu().numpy()

            # 计算中心和半径
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            radius_x = int((x2 - x1) / 2)
            radius_y = int((y2 - y1) / 2)

            # 如果是接近圆形的，使用平均半径
            radius = int((radius_x + radius_y) / 2)

            # 定义桌面轴点
            table_axis = {
                "center": np.array([center_x, center_y]),
                "top": np.array([center_x, center_y - radius]),
                "right": np.array([center_x + radius, center_y]),
                "bottom": np.array([center_x, center_y + radius]),
                "left": np.array([center_x - radius, center_y]),
            }

            # 计算透视变换矩阵
            src_points = np.float32(
                [
                    table_axis["top"],  # 上
                    table_axis["right"],  # 右
                    table_axis["bottom"],  # 下
                    table_axis["left"],  # 左
                ]
            )

            perspective_matrix = cv2.getPerspectiveTransform(src_points, DST_POINTS)

            # 调试：显示检测结果
            if self.debug:
                debug_image = image.copy()
                cv2.rectangle(
                    debug_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2
                )
                cv2.circle(debug_image, (center_x, center_y), radius, (255, 0, 0), 2)
                for name, point in table_axis.items():
                    cv2.circle(
                        debug_image, tuple(point.astype(int)), 5, (0, 0, 255), -1
                    )
                    cv2.putText(
                        debug_image,
                        name,
                        tuple(point.astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 255),
                        2,
                    )

                debug_image = resize_image_by_scale(debug_image, 0.5)
                cv2.imshow("模型圆形桌面检测", debug_image)
                cv2.waitKey(1)

            return True, table_axis, perspective_matrix

        except Exception as e:
            print(f"模型检测圆形桌面出错: {e}")
            return False, None, None

    def _order_points(self, pts):
        """
        按顺时针顺序排序四边形的点（左上，右上，右下，左下）

        Args:
            pts: 四个点的坐标数组

        Returns:
            排序后的点坐标数组
        """
        # 初始化坐标
        rect = np.zeros((4, 2), dtype=np.float32)

        # 计算加和，左上点之和最小，右下点之和最大
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]  # 左上
        rect[2] = pts[np.argmax(s)]  # 右下

        # 计算差值，右上点的差值最小，左下点的差值最大
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]  # 右上
        rect[3] = pts[np.argmax(diff)]  # 左下

        return rect
