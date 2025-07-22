"""
桌面检测模块
提供方形桌面和圆形桌面的检测功能，计算透视变换矩阵
"""

import cv2
import numpy as np
import sys
import os
from itertools import combinations
from copy import deepcopy
sys.path.append(os.path.join(os.path.dirname(__file__), "../../"))
from utils.custom_timer import CustomTimer
from utils.image_utils import resize_image_by_scale
import open3d as o3d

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
    def find_square_table_2(self,image, pcd_data):
        # 分离坐标和颜色信息  
        points = pcd_data[:, :3]  
        pcd = pcd_data.reshape([image.shape[0], image.shape[1], -1])
        

        with CustomTimer("get_table_pcd"):

            center_width = image.shape[1] // 8 
            center_height = image.shape[0] // 8  
    
            # 计算矩形区域的左上角和右下角坐标  
            center_x, center_y = image.shape[1] // 2, image.shape[0] // 2  
            start_x, start_y = max(0, center_x - center_width // 2), max(0, center_y - center_height // 2)  
            end_x, end_y = min(image.shape[1], center_x + center_width // 2), min(image.shape[0], center_y + center_height // 2)  
    
            # 创建一个与图像相同形状的掩码，但只在中心区域为True  
            center_mask = np.zeros(image.shape[:2], dtype=np.bool_)  
            center_mask[start_y:end_y, start_x:end_x] = True  
    
            # 使用掩码从点云数据中筛选出对应的点  
            pcd_test_indices = np.where(center_mask.flatten())  # 将掩码展平为一维，并找到True的位置  
            pcd_test_rgb = pcd_data[pcd_test_indices[0], :]  # 使用索引从pcd_data中选择点  
            pcd_test = pcd_test_rgb[:, :3]  # 提取RGB点云中的坐标部分 
            # pcd_test = pcd_data[:, :3]  # 提取RGB点云中的坐标部分 
        with CustomTimer("treat_table_pcd"):
            # 创建两个布尔数组，分别表示第三列的值大于600和小于1500
            conf1 = pcd_test[:, 2] > 600
            conf2 = pcd_test[:, 2] < 1500
            # 将这两个条件组合起来（逻辑与），仅保留同时满足两个条件的行
            mask = np.logical_and(conf1, conf2)

            # 使用布尔索引来选择满足条件的行
            pcd_table_filted_for_plane = pcd_test[mask]
        with CustomTimer("convert_table_pcd"):
            pcd_table_filted_for_plane = np.ascontiguousarray(pcd_table_filted_for_plane, dtype=np.float64)
            pcd_table_o3d_vec = o3d.utility.Vector3dVector(pcd_table_filted_for_plane)
            pcd_table_o3d = o3d.geometry.PointCloud()
            pcd_table_o3d.points = pcd_table_o3d_vec

        with CustomTimer("plane_seg"):
            plane_model, inliers = pcd_table_o3d.segment_plane(
                distance_threshold=0.1, ransac_n=10, num_iterations=100
            )
            a, b, c, d= plane_model
            print(f"Plane equation: {a:.2f}x + {b:.2f}y + {c:.2f}z + {d:.2f} = 0") 
        
        # with CustomTimer("重新做数据准备"):
        x0, y0, z0=pcd[center_y,center_x,:3]
        conf1_for_table = pcd_data[:, 2] > z0 - 400
        conf2_for_table = pcd_data[:, 2] < z0 + 400
        # 将这两个条件组合起来（逻辑与），仅保留同时满足两个条件的行
        mask_for_table = np.logical_and(conf1_for_table, conf2_for_table)
        indices_masked=np.where(mask_for_table)[0]
        
        with CustomTimer("计算平面+筛选"):
            plane_diff_bools = np.full([pcd_data.shape[0],], False)

        with CustomTimer("索引"):
            filted_data = pcd_data[mask_for_table][:, :3]
        with CustomTimer("计算"):
            plane_diff_value = np.abs(filted_data @ np.array([a,b,c]) + d)
        with CustomTimer("筛选"):
            plane_tolerance_indices = np.where(plane_diff_value<5)[0]
            plane_diff_bools[indices_masked[plane_tolerance_indices]] = True
            combined_mask = plane_diff_bools
        
        # with CustomTimer("筛出结果"):
        inliers_points = points[combined_mask]  
        
        width = image.shape[1]  # 图像宽度
        indices=np.where(combined_mask)[0]
        row_indices = indices // width  # 使用整除来获取行索引  
        col_indices = indices %  width   # 使用取模来获取列索引 
        coordinates = np.column_stack((col_indices, row_indices)) 
        corners = self.find_rectangle_corners(coordinates)
    
        table_corners = self._sort_corners(corners)
        # 计算透视变换矩阵
        src_points = np.float32([
                table_corners["top_left"],
                table_corners["top_right"],
                table_corners["bottom_right"],
                table_corners["bottom_left"]
        ])

        # 计算透视变换矩阵
        M = cv2.getPerspectiveTransform(
            src_points, DST_POINTS
        )
    
        return True, table_corners, M
    def find_square_table(self, image, threshold):
        """
       方形桌面检测

        Args:
            image: 输入图像

        Returns:
            成功标志，桌面角点坐标字典，透视变换矩阵
        """
        with CustomTimer("方形桌面检测"):
            # 图像预处理
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


            # OTSU
            #_, thresholded = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # 直接二值化
            _, thresholded = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

            # 调试显示预处理结果
            if self.debug:
                self._show_grayscale(gray, "1. Gray Image")
                self._show_grayscale(thresholded, "2. Thresholded Image")

            # 查找轮廓
            contours, _ = cv2.findContours(
                thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            if not contours:
                print("未找到任何轮廓")
                return False, None, None

            # 筛选包含图像中心的轮廓
            image_center = np.array([image.shape[1]/2, image.shape[0]/2])
            valid_contours = []
            for cnt in contours:
                if cv2.pointPolygonTest(cnt, tuple(image_center), False) >= 0:
                    valid_contours.append(cnt)

            # 选择最大面积轮廓
            if not valid_contours:
                print("未找到有效轮廓")
                return False, None, None
            
            largest_contour = max(valid_contours, key=cv2.contourArea)

            # 多边形逼近和凸包处理
            epsilon = 0.005 * cv2.arcLength(largest_contour, True)
            approx = cv2.approxPolyDP(largest_contour, epsilon, True)
            hull = cv2.convexHull(approx)
            corners = [point[0] for point in hull]

            # 调试显示轮廓处理结果
            if self.debug:
                contour_img = image.copy()
                cv2.drawContours(contour_img, [hull], -1, (0,255,0), 3)
                self._show_grayscale(contour_img, "3. Contour Processing")

            # 角点数量处理
            if len(corners) < 4:
                print("角点数量不足")
                return False, None, None
            
            # 处理多余角点（组合选择最大面积四边形）
            if len(corners) > 4:
                max_area = 0
                best_corners = []
                for comb in combinations(corners, 4):
                    ordered = self._order_points(np.array(comb))
                    area = cv2.contourArea(ordered)
                    if area > max_area:
                        max_area = area
                        best_corners = ordered
                corners = best_corners
            else:
                corners = self._order_points(np.array(corners))

            # 角点排序和命名
            table_corners = self._sort_corners(corners)
            # 计算透视变换矩阵
            src_points = np.float32([
                table_corners["top_left"],
                table_corners["top_right"],
                table_corners["bottom_right"],
                table_corners["bottom_left"]
            ])

            M = cv2.getPerspectiveTransform(src_points, DST_POINTS)

            # 调试显示
            if self.debug:
                debug_img = image.copy()
                # 显示角点标注
                for name, pt in table_corners.items():
                    x, y = pt.astype(int)
                    cv2.circle(debug_img, (x, y), 10, (0,0,255), -1)
                    cv2.putText(debug_img, name, (x-30,y-10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
                self._show_grayscale(debug_img, "4. Corner Annotation")
                
                # 显示透视变换结果
                warped = cv2.warpPerspective(debug_img, M, (TABLE_SIZE, TABLE_SIZE))
                self._show_grayscale(warped, "5. Warped Result")

            return True, table_corners, M

    def _show_grayscale(self, image, title):
        """统一处理灰度图显示"""
        if len(image.shape) == 3:
            display_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            display_img = image
            
        resized = resize_image_by_scale(display_img, 0.7)
        cv2.imshow(title, resized)
        cv2.waitKey(1)

    def _sort_corners(self, corners):
        """按顺时针排序并命名角点"""
        # 计算中心点
        center = np.mean(corners, axis=0)
        
        # 按极角排序
        sorted_corners = sorted(corners, 
                               key=lambda p: np.arctan2(p[1]-center[1], p[0]-center[0]))
        # 命名规则
        return {
            "top_left": sorted_corners[0],
            "top_right": sorted_corners[1],
            "bottom_right": sorted_corners[2],
            "bottom_left": sorted_corners[3]
        }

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
