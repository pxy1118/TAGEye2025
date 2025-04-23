"""
目标测量模块
提供对螺栓和垫片等目标的尺寸测量功能
"""

import cv2
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "../../"))
from utils.custom_timer import CustomTimer
from utils.image_utils import resize_image_by_scale


# 定义像素到实际长度的转换比例（毫米/像素）
MM_PER_PIXEL = 0.55  # 可按实际情况调整


class DetectedObject:
    """检测到的目标对象类"""

    def __init__(self, target_id, class_id=0, goal_a=0.0, goal_b=0.0, goal_c=0):
        """
        初始化检测到的目标对象

        Args:
            target_id: 目标ID
            class_id: 目标类别ID
            goal_a: A测量值（一般为长度）
            goal_b: B测量值（一般为宽度）
            goal_c: C测量值（一般为类型）
        """
        self.target_id = target_id
        self.class_id = class_id
        self.goal_a = goal_a
        self.goal_b = goal_b
        self.goal_c = goal_c


class ObjectMeasurement:
    """目标测量类，提供对目标的尺寸测量功能"""

    def __init__(self, debug=False):
        """
        初始化目标测量器

        Args:
            debug: 是否开启调试模式，开启后会显示调试信息和图像
        """
        self.debug = debug

    def cal_box_in_perspective(self, xyxy, perspective_matrix):
        """
        将边界框坐标从原始图像转换到透视变换后的图像

        Args:
            xyxy: 边界框坐标 [x1, y1, x2, y2]
            perspective_matrix: 透视变换矩阵

        Returns:
            透视变换后的边界框坐标
        """
        x1, y1, x2, y2 = xyxy

        # 定义四个角点
        corners = np.float32(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]  # 左上  # 右上  # 右下  # 左下
        )

        # 转换角点坐标
        transformed_corners = []
        for corner in corners:
            # 添加齐次坐标
            point = np.array([corner[0], corner[1], 1])
            # 应用透视变换
            transformed_point = perspective_matrix.dot(point)
            # 归一化
            transformed_point = transformed_point / transformed_point[2]
            transformed_corners.append(transformed_point[:2])

        # 计算变换后边界框的坐标
        transformed_corners = np.array(transformed_corners)
        x_min = np.min(transformed_corners[:, 0])
        y_min = np.min(transformed_corners[:, 1])
        x_max = np.max(transformed_corners[:, 0])
        y_max = np.max(transformed_corners[:, 1])

        return np.array([x_min, y_min, x_max, y_max])

    def cal_mask_in_perspective(self, mask_points, perspective_matrix):
        """
        将掩膜点坐标从原始图像转换到透视变换后的图像

        Args:
            mask_points: 掩膜点坐标数组
            perspective_matrix: 透视变换矩阵

        Returns:
            透视变换后的掩膜点坐标数组
        """
        if mask_points is None or len(mask_points) == 0:
            return None

        # 转换所有掩膜点坐标
        transformed_points = []
        for point in mask_points:
            # 添加齐次坐标
            point_hom = np.array([point[0], point[1], 1])
            # 应用透视变换
            transformed_point = perspective_matrix.dot(point_hom)
            # 归一化
            transformed_point = transformed_point / transformed_point[2]
            transformed_points.append(transformed_point[:2])

        return np.array(transformed_points)

    def measure_bolt(self, target_id, mask_points, warped_image, table_type=0):
        """
        测量螺栓的尺寸

        Args:
            target_id: 目标ID
            mask_points: 掩膜点坐标数组（透视变换后）
            warped_image: 透视变换后的图像
            table_type: 桌面类型（0为方形，1为圆形）

        Returns:
            检测到的螺栓对象
        """
        with CustomTimer("螺栓尺寸测量"):
            if mask_points is None or len(mask_points) < 3:
                print(f"螺栓{target_id}的掩膜点数量不足")
                return None

            try:
                # 创建掩膜图像
                mask = np.zeros(warped_image.shape[:2], dtype=np.uint8)
                points = np.int32([mask_points])
                cv2.fillPoly(mask, points, 255)

                # 计算螺栓的轮廓
                contours, _ = cv2.findContours(
                    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if not contours:
                    print(f"螺栓{target_id}未找到轮廓")
                    return None

                # 选择最大的轮廓
                contour = max(contours, key=cv2.contourArea)

                # 计算最小外接矩形
                rect = cv2.minAreaRect(contour)
                (center_x, center_y), (width, height), angle = rect

                # 确保width是长边
                if width < height:
                    width, height = height, width
                    angle += 90

                # 计算实际尺寸（毫米）
                length_mm = width * MM_PER_PIXEL
                diameter_mm = height * MM_PER_PIXEL

                # 判断螺栓类型（根据尺寸）
                bolt_type = self._determine_bolt_type(length_mm, diameter_mm)

                # 创建螺栓对象
                bolt = DetectedObject(
                    target_id=target_id,
                    class_id=bolt_type,
                    goal_a=length_mm,
                    goal_b=diameter_mm,
                    goal_c=bolt_type,  # 类型作为C值
                )

                # 调试：显示测量结果
                if self.debug:
                    debug_image = warped_image.copy()
                    box = cv2.boxPoints(rect)
                    box = np.int0(box)
                    cv2.drawContours(debug_image, [box], 0, (0, 255, 0), 2)

                    cv2.circle(
                        debug_image, (int(center_x), int(center_y)), 5, (0, 0, 255), -1
                    )

                    text = f"ID:{target_id}, Type:{bolt_type}, L:{length_mm:.2f}mm, D:{diameter_mm:.2f}mm"
                    cv2.putText(
                        debug_image,
                        text,
                        (int(center_x), int(center_y) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 0),
                        1,
                    )

                    cv2.imshow(f"螺栓{target_id}测量", debug_image)
                    cv2.waitKey(1)

                return bolt

            except Exception as e:
                print(f"测量螺栓{target_id}失败: {e}")
                return None

    def measure_spacer(self, target_id, xyxy, mask_points, warped_image, table_type=0):
        """
        测量垫片的尺寸

        Args:
            target_id: 目标ID
            xyxy: 边界框坐标（透视变换后）
            mask_points: 掩膜点坐标数组（透视变换后）
            warped_image: 透视变换后的图像
            table_type: 桌面类型（0为方形，1为圆形）

        Returns:
            检测到的垫片对象
        """
        with CustomTimer("垫片尺寸测量"):
            if mask_points is None or len(mask_points) < 3:
                print(f"垫片{target_id}的掩膜点数量不足")
                return None

            try:
                # 创建掩膜图像
                mask = np.zeros(warped_image.shape[:2], dtype=np.uint8)
                points = np.int32([mask_points])
                cv2.fillPoly(mask, points, 255)

                # 提取掩膜区域
                x1, y1, x2, y2 = map(int, xyxy)

                # 扩展边界框，确保包含整个目标
                padding = 5
                x1 = max(0, x1 - padding)
                y1 = max(0, y1 - padding)
                x2 = min(warped_image.shape[1], x2 + padding)
                y2 = min(warped_image.shape[0], y2 + padding)

                roi = warped_image[y1:y2, x1:x2]
                mask_roi = mask[y1:y2, x1:x2]

                if roi.size == 0 or mask_roi.size == 0:
                    print(f"垫片{target_id}的ROI区域为空")
                    return None

                # 应用掩膜
                spacer_roi = cv2.bitwise_and(roi, roi, mask=mask_roi)

                # 转换为灰度图
                gray = cv2.cvtColor(spacer_roi, cv2.COLOR_BGR2GRAY)

                # 阈值处理
                _, binary = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

                # 形态学操作清理噪点
                kernel = np.ones((3, 3), np.uint8)
                binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

                # 查找轮廓
                contours, _ = cv2.findContours(
                    binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if not contours:
                    print(f"垫片{target_id}未找到轮廓")
                    return None

                # 选择最大的轮廓
                contour = max(contours, key=cv2.contourArea)

                # 找到垫片的外接圆和内圆
                outer_diameter, inner_diameter = self._detect_spacer_diameters(
                    contour, binary
                )

                if outer_diameter == 0 or inner_diameter == 0:
                    print(f"垫片{target_id}的直径测量失败")
                    return None

                # 计算实际尺寸（毫米）
                outer_diameter_mm = outer_diameter * MM_PER_PIXEL
                inner_diameter_mm = inner_diameter * MM_PER_PIXEL

                # 判断垫片类型（根据尺寸）
                spacer_type = self._determine_spacer_type(
                    outer_diameter_mm, inner_diameter_mm
                )

                # 创建垫片对象
                spacer = DetectedObject(
                    target_id=target_id,
                    class_id=spacer_type,
                    goal_a=outer_diameter_mm,
                    goal_b=inner_diameter_mm,
                    goal_c=spacer_type,  # 类型作为C值
                )

                # 调试：显示测量结果
                if self.debug:
                    debug_image = spacer_roi.copy()

                    # 计算中心坐标
                    M = cv2.moments(contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                    else:
                        cx, cy = 0, 0

                    cv2.circle(
                        debug_image, (cx, cy), int(outer_diameter / 2), (0, 255, 0), 2
                    )
                    cv2.circle(
                        debug_image, (cx, cy), int(inner_diameter / 2), (255, 0, 0), 2
                    )

                    text = f"ID:{target_id}, Type:{spacer_type}, OD:{outer_diameter_mm:.2f}mm, ID:{inner_diameter_mm:.2f}mm"
                    cv2.putText(
                        debug_image,
                        text,
                        (5, 15),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 0),
                        1,
                    )

                    cv2.imshow(f"垫片{target_id}测量", debug_image)
                    cv2.waitKey(1)

                return spacer

            except Exception as e:
                print(f"测量垫片{target_id}失败: {e}")
                return None

    def _detect_spacer_diameters(self, contour, binary):
        """
        检测垫片的外径和内径

        Args:
            contour: 垫片轮廓
            binary: 二值图像

        Returns:
            外径和内径
        """
        try:
            # 计算中心坐标
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx, cy = binary.shape[1] // 2, binary.shape[0] // 2

            # 查找最小外接圆
            (_, _), radius = cv2.minEnclosingCircle(contour)
            outer_diameter = radius * 2

            # 查找内孔
            # 创建距离变换
            dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)

            # 找到距离变换的最大值及其位置
            _, _, _, max_loc = cv2.minMaxLoc(dist_transform)

            # 最大距离值是内孔半径
            inner_radius = dist_transform[max_loc[1], max_loc[0]]
            inner_diameter = inner_radius * 2

            return outer_diameter, inner_diameter

        except Exception as e:
            print(f"检测垫片直径失败: {e}")
            return 0, 0

    def _determine_bolt_type(self, length, diameter):
        """
        根据螺栓的长度和直径确定其类型

        Args:
            length: 螺栓长度（mm）
            diameter: 螺栓直径（mm）

        Returns:
            螺栓类型ID（1-5）
        """
        # 根据尺寸范围判断螺栓类型
        # 这些阈值需要根据实际情况调整
        if 25 <= length <= 30 and 7.5 <= diameter <= 9.5:
            return 1  # M8x30
        elif 15 <= length <= 20 and 7.5 <= diameter <= 9.5:
            return 2  # M8x20
        elif 35 <= length <= 45 and 7.5 <= diameter <= 9.5:
            return 3  # M8x40
        elif 15 <= length <= 20 and 5.5 <= diameter <= 7.0:
            return 4  # M6x20
        elif 25 <= length <= 30 and 5.5 <= diameter <= 7.0:
            return 5  # M6x30
        else:
            # 如果无法判断，可以根据直径做一个简单分类
            if diameter < 7.0:
                return 4  # 默认为M6
            else:
                return 1  # 默认为M8

    def _determine_spacer_type(self, outer_diameter, inner_diameter):
        """
        根据垫片的外径和内径确定其类型

        Args:
            outer_diameter: 垫片外径（mm）
            inner_diameter: 垫片内径（mm）

        Returns:
            垫片类型ID（6-10）
        """
        # 根据尺寸范围判断垫片类型
        # 这些阈值需要根据实际情况调整
        if 15 <= outer_diameter <= 17 and 8 <= inner_diameter <= 9.5:
            return 6  # M8垫片
        elif 11.5 <= outer_diameter <= 13.5 and 6 <= inner_diameter <= 7.5:
            return 7  # M6垫片
        elif 17.5 <= outer_diameter <= 19.5 and 8 <= inner_diameter <= 9.5:
            return 8  # M8大垫片
        elif 13.5 <= outer_diameter <= 15.5 and 6 <= inner_diameter <= 7.5:
            return 9  # M6大垫片
        elif 15.5 <= outer_diameter <= 17.5 and 6 <= inner_diameter <= 7.5:
            return 10  # M6特大垫片
        else:
            # 如果无法判断，根据内径做一个简单分类
            if inner_diameter < 7.5:
                return 7  # 默认为M6垫片
            else:
                return 6  # 默认为M8垫片
