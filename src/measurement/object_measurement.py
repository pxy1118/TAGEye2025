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

RECT_TABLE_LENGTH = 550  # 方桌的边长
PTable_Len = 1000 
RECT_LENGTH_PER_PIXEL = RECT_TABLE_LENGTH / PTable_Len  # 像素数与桌边长比例


class DetectedObject:
    """检测到的目标对象类"""

    def __init__(self, target_id, class_id=0, goal_a=0.0, goal_b=0.0, goal_c=0):
        """
        初始化检测到的目标对象

        Args:
            target_id: 目标ID
            class_id: 区域ID
            goal_a: A测量值（长度）
            goal_b: B测量值（宽度）
            goal_c: C测量值（类型）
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
        self.MM_PER_PIXEL = 0.55  # 可按实际情况调整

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
    def pca_compute_axes(self, xy, warp_image, table_type):
        # 计算质心
        centroid = np.mean(xy, axis=0)

        if table_type == 0:
            zone_num = self._determine_type_r1(
                centroid[0], 
                centroid[1], 
                warp_image.shape[1], 
                warp_image.shape[0]
            )
        else:
            zone_num = None  # 处理其他table_type的情况

        # 将点减去质心以中心化数据
        centered_polygon = xy - centroid

        # 计算协方差矩阵
        cov_matrix = np.cov(centered_polygon, rowvar=False)

        # 对协方差矩阵进行特征值分解
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

        # 最大的特征值对应的特征向量是长轴方向
        idx = np.argmax(eigenvalues)
        long_axis_direction = eigenvectors[:, idx]

        # 短轴方向通过长轴方向垂直获得
        short_axis_direction = np.array([-long_axis_direction[1], long_axis_direction[0]])

        cv2.polylines(warp_image, [xy.astype(np.int32)], True, (0, 255, 0), 2)

        return long_axis_direction, short_axis_direction, zone_num, centroid
    def line_intersection(self, slope1, intercept1, slope2, intercept2):
        a1, c1 = slope1
        b1, d1 = intercept1

        a2, c2 = slope2
        b2, d2 = intercept2

        # 构建系数矩阵
        A = np.array([[a1, -a2], [c1, -c2]])
        # 构建常数向量
        b = np.array([b2 - b1, d2 - d1])
        # 解矩阵方程
        t, s = np.linalg.solve(A, b)
        # 计算交点坐标
        x = a1 * t + b1
        y = c1 * t + d1
        return x, y
    
    def point_on_segment(self, point, segment):
        x, y = point
        (x1, y1), (x2, y2) = segment

        # 判断点是否在边的范围内
        if min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
            return True
        return False

    def find_furthest_intersection(self, polygon, axis):
        # 计算质心
        centroid = np.mean(polygon, axis=0)

        # 首先确保方向向量是一个单位向量
        axis = axis / np.linalg.norm(axis)

        # polygon = adjust_pts_order(polygon)

        intersections = []

        # 处理轮廓每一条边
        for i in range(len(polygon)):
            # 获取当前线段的两个端点
            start = polygon[i % len(polygon)]
            end = polygon[(i + 1) % len(polygon)]

            direction = end - start
            direction = direction / np.linalg.norm(direction)

            cross_product = np.cross(axis, direction)
            if np.isclose(np.linalg.norm(cross_product), 0):
                continue

            x_o, y_o = self.line_intersection(axis, centroid, direction, start)
            in_flag = self.point_on_segment((x_o, y_o), [start, end])
            if in_flag:
                intersections.append([x_o, y_o])

        intersections = np.array(intersections)
        if len(intersections) == 2:
            dis = np.linalg.norm(intersections[0] - intersections[1])
            return dis, intersections[0], intersections[1]
        else:
            return None, None, None
    
    def measure_bolt(self, target_id, xy, warped_image, table_type=0):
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
            try:
                long_axis_direction, short_axis_direction, bolt_type, centroid = self.pca_compute_axes(xy,warped_image,table_type)
                long_axis_length_pic, lap1, lap2 = self.find_furthest_intersection(
                    xy, long_axis_direction
                )

                short_axis_length_pic, sap1, sap2 = self.find_furthest_intersection(
                    xy, short_axis_direction
                )
                if long_axis_length_pic is None or short_axis_length_pic is None:
                    return None
                short_axis_length_pic = (
                    short_axis_length_pic 
                )

                LENGTH_PER_PIXEL = (
                    RECT_LENGTH_PER_PIXEL 
                )

                goal_a = short_axis_length_pic * LENGTH_PER_PIXEL
                goal_b = long_axis_length_pic * LENGTH_PER_PIXEL


                # 获取图像尺寸
                image_height, image_width = warped_image.shape[:2]
                

                # 创建螺栓对象
                bolt = DetectedObject(
                    target_id=target_id,
                    class_id=1,
                    goal_a=goal_a,
                    goal_b=goal_b,
                    goal_c=bolt_type,  # 类型作为C值
                )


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

            # 1. 预处理（灰度图 + CLAHE均衡化）
            gray_img = cv2.cvtColor(spacer_roi, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(10, 10))
            gray_equalized = clahe.apply(gray_img)
            
            # 调试：显示预处理结果
            if self.debug:
                cv2.imshow(f"垫片{target_id}-预处理", gray_equalized)
                cv2.waitKey(1)

            # 2. 二值化（反转二值图，垫片区域为白色）
            _, binary = cv2.threshold(gray_equalized, 180, 255, cv2.THRESH_BINARY_INV)
            
            # 3. 泛洪填充分割内外区域
            # 填充外部区域（保留内部孔洞）
            inner_img = self._flood_fill(binary, (0, 0), 255)
            inner_img = cv2.bitwise_not(inner_img)  # 反色
            
            # 填充内部区域（保留外部轮廓）
            seed_point = (binary.shape[1] // 2, binary.shape[0] // 2)
            outer_img = self._flood_fill(binary, seed_point, 255)

            # 4. 形态学开操作去噪
            inner_img = self._morph_open_treat(inner_img)
            outer_img = self._morph_open_treat(outer_img)
            
            # 调试：显示分割结果
            if self.debug:
                cv2.imshow(f"垫片{target_id}-内部分割", inner_img)
                cv2.imshow(f"垫片{target_id}-外部分割", outer_img)
                cv2.waitKey(1)

            # 5. 提取最大连通分量
            inner_max = self._max_component_mask(inner_img)
            outer_max = self._max_component_mask(outer_img)
            
            # 调试：显示连通分量
            if self.debug:
                cv2.imshow(f"垫片{target_id}-内部分量", inner_max)
                cv2.imshow(f"垫片{target_id}-外部分量", outer_max)
                cv2.waitKey(1)

            inner_center, inner_radius = self._find_enclosing_circle(inner_max)  # 修改为返回圆心和半径
            outer_center, outer_radius = self._find_enclosing_circle(outer_max)  # 修改为返回圆心和半径
        
            # 检查是否成功检测到圆
            if inner_radius == 0 or outer_radius == 0:
                print(f"垫片{target_id}的直径测量失败")
                return None
        
            # 计算内外圆圆心的平均值
            center_x = (inner_center[0] + outer_center[0]) / 2
            center_y = (inner_center[1] + outer_center[1]) / 2
        
            inner_diameter = inner_radius * 2
            outer_diameter = outer_radius * 2

            # 计算实际尺寸（毫米）
            outer_diameter_mm = outer_diameter * self.MM_PER_PIXEL
            inner_diameter_mm = inner_diameter * self.MM_PER_PIXEL

            image_height, image_width = warped_image.shape[:2]
            
            # 判断垫片类型（传入圆心平均值）
            spacer_type = self._determine_type_r1(
                center_x,
                center_y,
                image_height,
                image_width,
            )

            spacer = DetectedObject(
                    target_id = target_id,
                    class_id = 2,
                    goal_a=outer_diameter_mm,
                    goal_b=inner_diameter_mm,
                    goal_c=spacer_type,  # 类型作为C值
                )

            # 调试：显示测量结果
            if self.debug:
                debug_image = spacer_roi.copy()
                center = (debug_image.shape[1]//2, debug_image.shape[0]//2)
                
                # 绘制内外圆
                cv2.circle(
                    debug_image, center, int(outer_diameter/2), (0, 255, 0), 2
                )
                cv2.circle(
                    debug_image, center, int(inner_diameter/2), (255, 0, 0), 2
                )

                text = f"ID:{target_id} OD:{outer_diameter_mm:.2f}mm ID:{inner_diameter_mm:.2f}mm"
                cv2.putText(
                    debug_image,
                    text,
                    (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    1,
                )

                window_name = f"垫片{target_id}测量结果"
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, 400, 300)
                cv2.imshow(window_name, debug_image)
                cv2.waitKey(1)

            return spacer

        except Exception as e:
            print(f"测量垫片{target_id}失败: {e}")
            return None

    def _flood_fill(self, binary, seed_point, fill_color):
        """泛洪填充"""
        filled_image = binary.copy()
        cv2.floodFill(
            filled_image,
            None,
            seed_point,
            fill_color,
            loDiff=0,
            upDiff=128
        )
        return filled_image

    def _morph_open_treat(self, binary):
        """形态学开操作去噪"""
        kernel = np.ones((3, 3), dtype=np.uint8)
        return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    def _max_component_mask(self, binary):
        """提取最大连通分量"""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8, ltype=cv2.CV_32S
        )
        
        if num_labels <= 1:
            return np.zeros_like(binary)
        
        # 忽略背景(索引0)，找最大面积组件
        max_label = 1
        max_area = stats[1, cv2.CC_STAT_AREA]
        for i in range(2, num_labels):
            if stats[i, cv2.CC_STAT_AREA] > max_area:
                max_area = stats[i, cv2.CC_STAT_AREA]
                max_label = i
        
        mask = np.zeros_like(binary)
        mask[labels == max_label] = 255
        return mask

    def _find_enclosing_circle(self, binary):
        """检测最小外接圆，返回圆心和半径"""
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return (0, 0), 0.0  # 返回默认圆心和半径s
    
        # 合并所有轮廓（处理可能的碎片）
        all_contours = np.vstack(contours)
        (x, y), radius = cv2.minEnclosingCircle(all_contours)
        return (x, y), radius  # 返回圆心坐标和半径
    def _determine_type_r1(self, center_x, center_y, image_width, image_height):
        """
        根据质心的位置确定其所在的区域类型
    
        Args:
            center_x: 质心x坐标（透视变换后的图像坐标系）
            center_y: 质心y坐标（透视变换后的图像坐标系）
            image_width: 透视变换后图像的宽度
            image_height: 透视变换后图像的高度
    
        Returns:
            区域ID（1-25）
        """
        # 将桌面划分为5x5的网格
        cols = 5
        rows = 5
    
        # 计算每个小区域的宽度和高度
        cell_width = image_width / cols
        cell_height = image_height / rows
    
        # 计算质心所在的列和行
        col = int(center_x // cell_width)
        row = int(center_y // cell_height)
    
        # 确保索引不越界（例如质心坐标等于image_width/image_height时）
        col = min(col, cols - 1)
        row = min(row, rows - 1)
    
        # 区域编号从1到25（左上角为1，右下角为25）
        region_id = row * cols + col + 1
    
        return region_id
        
