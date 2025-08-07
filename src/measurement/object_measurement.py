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

RECT_TABLE_LENGTH = 550  
PTable_Len = 1100 
RECT_LENGTH_PER_PIXEL = RECT_TABLE_LENGTH / PTable_Len  
class DetectedObject:
    """检测到的目标对象类"""

    def __init__(self, target_id, class_id=0, goal_a=0.0, goal_b=0.0, goal_c=0):
        """
        初始化检测到的目标对象

        Args:
            target_id: 目标ID，用于区分不同的目标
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
        self.MM_PER_PIXEL = RECT_LENGTH_PER_PIXEL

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
    def pca_compute_axes(self, xy, table_type,warped_image):
        """使用PCA计算多边形的长轴和短轴方向"""
        # 计算质心
        centroid = np.mean(xy, axis=0)

        zone_num =  self.cal_zone(centroid,warped_image,table_type)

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

        cv2.polylines(warped_image, [xy.astype(np.int32)], True, (0, 255, 0), 2)

        return long_axis_direction, short_axis_direction, zone_num, centroid
    def line_intersection(self, slope1, intercept1, slope2, intercept2):
        """计算两条直线的交点"""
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
        """判断点是否在线段上"""
        x, y = point
        (x1, y1), (x2, y2) = segment

        # 判断点是否在边的范围内
        if min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
            return True
        return False

    def find_furthest_intersection(self, polygon, axis):
        """计算多边形与指定轴的最远交点"""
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
        elif len(intersections) > 2:
        # 计算每对点之间的欧氏距离
        # 计算点之间的差值
            differences = intersections[:, np.newaxis, :] - intersections[np.newaxis, :, :]

        # 计算差值的平方
            squared_distances = np.sum(differences**2, axis=-1)

        # 计算欧氏距离
            distances = np.sqrt(squared_distances)

        # 获取距离最大值的索引
            max_index = np.argmax(distances)

        # 将索引转换成坐标
            n_points = len(intersections)
            row = max_index // n_points
            col = max_index % n_points

        # 获取距离最大值及对应的点坐标
            max_distance = distances[row, col]
            point1 = intersections[row]
            point2 = intersections[col]

            return max_distance, point1, point2
        return None, None, None
    def measure_along_line(self, image, pt1, pt2, num_points=100):
        """
        沿线段测量灰度值变化
        
        参数:
            image: 灰度图像
            pt1: 线段起点
            pt2: 线段终点
            num_points: 采样点数
            
        返回:
            gray_values: 沿线的灰度值数组
            positions: 沿线的位置数组
        """
        # 转换为浮点数
        pt1 = np.array(pt1, dtype=np.float32)
        pt2 = np.array(pt2, dtype=np.float32)
        
        # 计算线段方向和长度
        direction = pt2 - pt1
        length = np.linalg.norm(direction)
        
        if length == 0:
            return np.zeros(num_points), np.linspace(0, 1, num_points)
        
        # 单位方向向量
        unit_direction = direction / length
        
        # 生成采样点
        t_values = np.linspace(0, length, num_points)
        positions = []
        gray_values = []
        
        # 获取图像尺寸
        h, w = image.shape
        
        for t in t_values:
            # 计算采样点坐标
            point = pt1 + t * unit_direction
            x, y = point
            
            # 检查是否在图像范围内
            if 0 <= x < w and 0 <= y < h:
                # 双线性插值获取灰度值
                x0, y0 = int(np.floor(x)), int(np.floor(y))
                x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
                
                # 四个相邻像素
                Ia = image[y0, x0]
                Ib = image[y0, x1]
                Ic = image[y1, x0]
                Id = image[y1, x1]
                
                # 计算权重
                wa = (x1 - x) * (y1 - y)
                wb = (x - x0) * (y1 - y)
                wc = (x1 - x) * (y - y0)
                wd = (x - x0) * (y - y0)
                
                # 双线性插值
                gray_value = wa * Ia + wb * Ib + wc * Ic + wd * Id
                gray_values.append(gray_value)
                positions.append(t)
            else:
                gray_values.append(0)
                positions.append(t)
        
        return np.array(gray_values), np.array(positions)
    
    def find_jump_points(self, gray_values, positions, threshold_ratio=0.25):
        """
        在灰度值数组中寻找跳变点
        
        参数:
            gray_values: 灰度值数组
            positions: 位置数组
            min_distance: 最小跳变点间距(像素)
            threshold_ratio: 跳变阈值比例
            
        返回:
            jump_points: 检测到的跳变点位置
        """
        # 计算灰度差分
        gray_diff = np.diff(gray_values)
        abs_diff = np.abs(gray_diff)
        # 设置跳变阈值
        max_diff = np.max(abs_diff)
        threshold = max_diff * threshold_ratio
        
        # 找到所有超过阈值的跳变点
        candidate_indices = np.where(abs_diff > threshold)[0]
        
        if len(candidate_indices) == 0:
            return []
        
        jump_points = []

        for i in range(len(candidate_indices)):
            index = candidate_indices[i]

            jump_points.append(positions[index])
        
        return jump_points    
    def measure_bolt(self, target_id, xy, warped_image, table_type=0):
        """
        测量螺栓的尺寸

        Args:
            target_id: 目标ID
            mask_points: 掩膜点坐标数组（透视变换后）
            warped_image: 透视变换后的图像
            table_type: 桌面类型（0为方形，1为圆形，现在用作轮次，0->R1,1->R2）

        Returns:
            检测到的螺栓对象
        """
        with CustomTimer("螺栓尺寸测量"):
            try:
                if len(warped_image.shape) == 3:
                    gray_image = cv2.cvtColor(warped_image, cv2.COLOR_BGR2GRAY)
                else:
                    gray_image = warped_image
                long_axis_direction, short_axis_direction, bolt_type, centroid = self.pca_compute_axes(xy,table_type,warped_image)
                long_axis_length_pic, lap1, lap2 = self.find_furthest_intersection(
                    xy, long_axis_direction
                )

                short_axis_length_pic, sap1, sap2 = self.find_furthest_intersection(
                    xy, short_axis_direction
                )
                if long_axis_length_pic < 30:
                    # 在质心周围采样灰度值并寻找跳变点
                    radius = 8          # 可根据实际图像分辨率调整
                    search_roi = gray_image[
                        max(0, int(centroid[1]) - radius): int(centroid[1]) + radius,
                        max(0, int(centroid[0]) - radius): int(centroid[0]) + radius
                    ]
                    sobelx = cv2.Sobel(search_roi, cv2.CV_64F, 1, 0, ksize=3)  # x 方向梯度
                    sobely = cv2.Sobel(search_roi, cv2.CV_64F, 0, 1, ksize=3)  # y 方向梯度

                    mag = np.sqrt(sobelx**2 + sobely**2)
                    thresh = np.percentile(mag, 95)      
                    mask = mag > thresh

                    if np.any(mask):
                        mean_dx = np.mean(sobelx[mask])
                        mean_dy = np.mean(sobely[mask])
                    
                    new_short_dir = np.array([mean_dx, mean_dy])
                    new_short_dir = new_short_dir / (np.linalg.norm(new_short_dir) + 1e-6)

                    new_long_dir = np.array([-new_short_dir[1], new_short_dir[0]])
                    
                    # 用新方向重新计算长短轴
                    long_axis_length_pic_new, lap1_new, lap2_new= self.find_furthest_intersection(
                        xy, new_long_dir
                    )
                    short_axis_length_pic_new, sap1_new, sap2_new = self.find_furthest_intersection(
                        xy, new_short_dir
                    )
                    print(long_axis_length_pic,long_axis_length_pic_new)
                    if long_axis_length_pic_new < long_axis_length_pic:
                        long_axis_length_pic = long_axis_length_pic_new
                        short_axis_length_pic = short_axis_length_pic_new
                        lap1, lap2 = lap1_new, lap2_new
                        sap1, sap2 = sap1_new, sap2_new
                    image_show = warped_image.copy()
                    cv2.line(image_show, tuple(lap1.astype(int)), tuple(lap2.astype(int)), (0, 255, 0), 2)
                    cv2.line(image_show, tuple(sap1.astype(int)), tuple(sap2.astype(int)), (0, 255, 0), 2)
                    cv2.circle(image_show, tuple(centroid.astype(int)), 5, (0, 0, 255), -1)
                    cv2.putText(image_show, f"ID: {target_id}", tuple(centroid.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    image_show = resize_image_by_scale(image_show, 1)
                    cv2.imshow("bolt", image_show)
                    cv2.waitKey(0)
                           
                if long_axis_length_pic is None or short_axis_length_pic is None:
                    return None

                gray_values, positions = self.measure_along_line(
                    gray_image, sap1, sap2, num_points=30
                )
                # 寻找跳变点
                jump_points = self.find_jump_points(gray_values, positions)
            
                # 计算螺栓宽度(短轴)
                if len(jump_points) >= 2:
                    # 取最远两个跳变点作为螺栓边缘
                    min_jump = np.min(jump_points)
                    max_jump = np.max(jump_points)
                    # 计算跳变点之间的欧氏距离
                    bolt_width_pixels = max_jump - min_jump
                else:
                    # 如果找不到足够的跳变点，使用原始测量值
                    bolt_width_pixels = short_axis_length_pic * 0.5
                    print(f"螺栓{target_id}在短轴上检测到不足的跳变点，使用经验测量值")

                LENGTH_PER_PIXEL = (
                    RECT_LENGTH_PER_PIXEL 
                )
                # 绘制螺栓检测结果图像
                # 利用函数resize_image_by_scale调整图像大小
                if self.debug:
                    image_show = warped_image.copy()
                    cv2.line(image_show, tuple(lap1.astype(int)), tuple(lap2.astype(int)), (0, 255, 0), 2)
                    cv2.line(image_show, tuple(sap1.astype(int)), tuple(sap2.astype(int)), (0, 255, 0), 2)
                    cv2.circle(image_show, tuple(centroid.astype(int)), 5, (0, 0, 255), -1)
                    cv2.putText(image_show, f"ID: {target_id}", tuple(centroid.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    image_show = resize_image_by_scale(image_show, 1)
                    cv2.imshow("bolt", image_show)
                    cv2.waitKey(1)

                goal_a = bolt_width_pixels * LENGTH_PER_PIXEL
                goal_b = long_axis_length_pic * LENGTH_PER_PIXEL
                 
                # 创建螺栓对象
                bolt = DetectedObject(
                    target_id=target_id,
                    class_id=1,
                    goal_a=goal_a,
                    goal_b=goal_b,
                    goal_c=bolt_type, 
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
        with CustomTimer("垫片尺寸测量"):
            try:
                padding = 0
                xyxy_np = np.array(xyxy, dtype=np.float32)
                xyxy_np[:2] -= padding
                xyxy_np[2:] += padding
                x1, y1, x2, y2 = xyxy_np.astype(np.int32)
                center = np.array([(x1 + x2) // 2, (y1 + y2) // 2], dtype=np.int32)
                zone_num = self.cal_zone(center, warped_image,table_type)

                # 检查边界框是否超出图像范围
                if (x1 < 0 or y1 < 0 or x2 > warped_image.shape[1] or y2 > warped_image.shape[0]):
                    print(f"垫片{target_id}的边界框超出图像范围: {xyxy}")
                    return None
            
                # 截取垫片区域并转换为灰度
                spacer_region = warped_image[y1:y2, x1:x2]
                spacer_region = cv2.cvtColor(spacer_region, cv2.COLOR_BGR2GRAY)
            
                # 获取垫片区域的尺寸
                height, width = spacer_region.shape
            
                # ===== 测量外径 =====
                # 水平中心线

                hori_line = spacer_region[height//2, :]
                hori_diff = np.abs(np.diff(hori_line))
                hori_threshold = 0.95 * np.max(hori_diff)
                hori_edges = np.where(hori_diff > hori_threshold)[0]
                # 垂直中心线
                vert_line = spacer_region[:, width//2]
                vert_diff = np.abs(np.diff(vert_line))
                vert_threshold = 0.95 * np.max(vert_diff)
                vert_edges = np.where(vert_diff > vert_threshold)[0]
                # 计算外径（取水平/垂直方向的最大跨度）
                outer_h = hori_edges[-1] - hori_edges[0] if len(hori_edges) >= 2 else x2-x1
                outer_v = vert_edges[-1] - vert_edges[0] if len(vert_edges) >= 2 else y2-y1
                outer_diameter_pixels = max(outer_h, outer_v)
                d_outer_mm = outer_diameter_pixels * RECT_LENGTH_PER_PIXEL

                # ===== 测量内径 =====
                # 取中心区域（排除边缘干扰）
                inner_region = spacer_region[height//8:7*height//8, width//8:7*width//8]
                inner_height, inner_width = inner_region.shape
            
                # 水平中心线跳变点
                inner_hori = inner_region[inner_height//2, :]
                inner_hori_diff = np.abs(np.diff(inner_hori))

                # 垂直中心线跳变点
                inner_vert = inner_region[:, inner_width//2]
                inner_vert_diff = np.abs(np.diff(inner_vert))

                if len(inner_hori_diff) > 0 and len(inner_vert_diff) > 0:
                    inner_threshold_1 = 0.75 * np.max(inner_hori_diff)
                    inner_edges_1 = np.where(inner_hori_diff > inner_threshold_1)[0]

                    inner_threshold_2 = 0.75 * np.max(inner_vert_diff)
                    inner_edges_2 = np.where(inner_vert_diff > inner_threshold_2)[0]

                    # 计算内径
                    if len(inner_edges_1) >= 2 and len(inner_edges_2) >= 2:
                        inner_diameter_pixels = min(inner_edges_1[-1] - inner_edges_1[0], inner_edges_2[-1] - inner_edges_2[0])
                        print("内径计算成功")
                    else:
                        # 备用方案：使用外径比例估算
                        inner_diameter_pixels = outer_diameter_pixels * 0.5
                else:
                    # 当无法检测跳变时使用备用方案
                    inner_diameter_pixels = outer_diameter_pixels * 0.5
            
                d_inner_mm = inner_diameter_pixels * RECT_LENGTH_PER_PIXEL
                
                if self.debug:
                    # 调试图片绘制
                    image_show = warped_image.copy()
                    cv2.rectangle(image_show, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.circle(image_show, tuple(center.astype(int)), 5, (0, 0, 255), -1)
                    # 绘制外径和内径（使用d_outer_mm和d_inner_mm）
                    cv2.circle(image_show, (center[0], center[1]), int(d_outer_mm / 2 / RECT_LENGTH_PER_PIXEL), (0, 255, 0), 2)
                    cv2.circle(image_show, (center[0], center[1]), int(d_inner_mm / 2 / RECT_LENGTH_PER_PIXEL), (0, 0, 255), 2)
                    cv2.putText(image_show, f"ID: {target_id}", tuple(center.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    image_show = resize_image_by_scale(image_show, 1)
                    cv2.imshow("spacer", image_show)
                    print(f"垫片{target_id}测量结果: 外径={d_outer_mm:.2f}mm, 内径={d_inner_mm:.2f}mm, 区域={zone_num}")
                                
                spacer = DetectedObject(
                    target_id=target_id,
                    class_id=2,
                    goal_a=d_inner_mm,
                    goal_b=d_outer_mm,
                    goal_c=zone_num,
                )

                return spacer   
            except Exception as e:
                print(f"测量垫片{target_id}失败: {e}")
                return None
    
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
    def _determine_type_r2(self, center_x, center_y, image_width, image_height):
        """
        根据质心的位置确定其所在的区域类型
    
        Args:
            center_x: 质心x坐标（透视变换后的图像坐标系）
            center_y: 质心y坐标（透视变换后的图像坐标系）
            image_width: 透视变换后图像的宽度
            image_height: 透视变换后图像的高度
    
        Returns:
            区域ID（1-4）
        """
        # 将桌面划分为2*2的网格
        cols = 2
        rows = 2
    
        # 计算每个小区域的宽度和高度
        cell_width = image_width / cols
        cell_height = image_height / rows
    
        # 计算质心所在的列和行
        col = int(center_x // cell_width)
        row = int(center_y // cell_height)
    
        # 确保索引不越界（例如质心坐标等于image_width/image_height时）
        col = min(col, cols - 1)
        row = min(row, rows - 1)
    
        # 区域编号从1到4（左上角为1，右下角为3）attention!
        region_id = row * cols + col + 1
        
        if region_id == 3:
            region_id = 4
        elif region_id == 4:
            region_id = 3
    
        return region_id
    def cal_zone(self,point: np.ndarray,warped_image: np.ndarray,table_type: int) -> int:
        """
        计算目标点所在的区域。

        Args:

            point: 目标点的坐标 (x, y)
            warped_image: 透视变换后的图像

        Returns:
            区域编号（1-25/1-4）
        """
        # 获取图像的宽度和高度
        image_width, image_height = warped_image.shape[1], warped_image.shape[0]
        # 计算目标点在透视变换后的图像中的坐标
        center_x, center_y = point
        # 根据目标点的位置确定其所在的区域类型
        if table_type == 0:
            region_id = self._determine_type_r1(center_x, center_y, image_width, image_height)
        else:
            region_id = self._determine_type_r2(center_x, center_y, image_width, image_height)
        # 调试：打印区域编号
        if self.debug:
            print(f"区域编号: {region_id}")
        return region_id
        
        
