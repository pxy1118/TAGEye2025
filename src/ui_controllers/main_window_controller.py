"""
主窗口UI控制器
负责处理UI事件和业务逻辑
"""

import os
import sys
from collections import defaultdict
from queue import Queue
from PySide6.QtWidgets import QMainWindow, QApplication
from PySide6.QtCore import QTimer, QStringListModel, Signal, QObject
from PySide6.QtGui import Qt
import matplotlib.pyplot as plt
import numpy as np
# 添加项目根目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from utils.cv2qt_utils import show_pic_in_label
from utils.custom_timer import CustomTimer
from utils.image_utils import resize_image_by_scale
from src.camera.camera_instance import CameraInstance
from src.detection.detect_model import DetectModel
from src.detection.table_detector import TableDetector 
from src.measurement.object_measurement import ObjectMeasurement, DetectedObject
from src.communication.referee_communicator import RefereeBoxCommunicator

class MainWindowController:
    """主窗口控制器类，处理UI事件和业务逻辑"""

    def __init__(self, ui, config=None):
        """
        初始化主窗口控制器

        Args:
            ui: UI对象，包含界面元素
            config: 配置对象（可选）
        """
        self.ui = ui
        self.config = config or {}

        # 初始化模型路径
        self.model_path = self.config.get("model_path", "resources/models/best.pt")
        self.round_table_model_path = self.config.get(
            "round_table_model_path", "resources/models/round_table.pt"
        )
        self.result_file_path = self.config.get(
            "result_file_path", "resources/data/result.txt"
        )

        # 初始化成员变量
        self.cam_control = None
        self.is_depth_add = True
        self.model = None
        self.round_table_model = None
        self.table_detector = None
        self.object_measurement = None
        self.communicator = None

        self._fps_queue = Queue(5)
        self.fps = 0
        self.table_type = 0  
        self._is_detect_started = False

        # 检测结果
        self.count = 0
        self.bolt_dict = {}
        self.spacer_dict = {}
        self.cnt_bolt = defaultdict(lambda: 0)
        self.cnt_spacer = defaultdict(lambda: 0)
        self.max_detect_num = 0
        self.best_bolt = None
        self.best_spacer = None
        self.perspective_matrix = None
        self.model = None
        self.round_table_model = None
        # 初始化结果列表模型
        self.result_list_model = QStringListModel()
        self.ui.listViewResults.setModel(self.result_list_model)

        # 连接UI事件
        self._connect_signals()

        # 初始化各个组件
        self._init_components()

    def _connect_signals(self):
        """连接UI信号与槽"""
        # 相机控制按钮
        self.ui.buttonOpenCam.clicked.connect(self._open_cam)
        self.ui.buttonCloseCam.clicked.connect(self._close_cam)
        self.ui.checkboxDepthAdd.stateChanged.connect(self._set_depth_add)

        # 检测控制按钮
        self.ui.buttonStartSquareDetection.clicked.connect(self._start_square_detection)
        self.ui.buttonStartRoundDetection.clicked.connect(self._start_round_detection)
        self.ui.buttonStopDetection.clicked.connect(self._stop_detection)

        # 转台控制按钮
        self.ui.buttonTurnTable.clicked.connect(self._turn_table)

    def _init_components(self):
        """初始化各个组件"""
        # 初始化通信模块
        self.communicator = RefereeBoxCommunicator()

        # 初始化桌面检测器
        self.table_detector = TableDetector(debug=self.config.get("debug",True))

        # 初始化目标测量器
        self.object_measurement = ObjectMeasurement(debug=self.config.get("debug",True))

        # 设置UI状态
        self.ui.labelStatus.setText("状态: 已就绪")

    def _load_models(self):
        """加载目标检测模型"""
        with CustomTimer("加载模型"):
            try:
                # 加载主检测模型
                self.model = DetectModel(self.model_path)

                # 加载圆桌检测模型
                self.round_table_model = DetectModel(self.round_table_model_path)

                # 预热模型
                if  self.model and self.cam_control:
                    color_image = self.cam_control.get_color_frame()
                    if color_image is not None:
                        self.model.predict(color_image)
                print("*************successfully loaded models*************")
                if self.round_table_model and self.cam_control:
                    color_image = self.cam_control.get_color_frame()
                    if color_image is not None:
                        self.round_table_model.predict(color_image)

                return True
            except Exception as e:
                print(f"加载模型失败: {e}")
                return False

    def _open_cam(self):
        """打开相机或视频源"""
        if self.cam_control is None:
            # 检查是否使用视频模式
            video_config = self.config.get("video", {})
            self.cam_control = CameraInstance(video_config)

        # 启动相机帧更新
        self.cam_control.start_update_frame()

        # 创建定时器更新UI显示
        self.show_pic_timer = QTimer()
        self.show_pic_timer.setInterval(30)  # 30ms更新一次，约33FPS
        self.show_pic_timer.timeout.connect(self._show_pic_timer_func)
        self.show_pic_timer.start()

        # 更新UI状态
        self.ui.buttonOpenCam.setEnabled(False)
        self.ui.buttonCloseCam.setEnabled(True)
        self.ui.buttonStartSquareDetection.setEnabled(True)
        self.ui.buttonStartRoundDetection.setEnabled(True)
        self.ui.buttonTurnTable.setEnabled(True)

        # 加载模型
        self._load_models()

    def _close_cam(self):
        """关闭相机"""
        if self.cam_control:
            # 停止帧更新
            self.cam_control.stop_update_frame()

            # 停止检测
            self._stop_detection()

            # 停止定时器
            self.show_pic_timer.stop()

            # 更新UI状态
            self.ui.buttonOpenCam.setEnabled(True)
            self.ui.buttonCloseCam.setEnabled(False)
            self.ui.buttonStartSquareDetection.setEnabled(False)
            self.ui.buttonStartRoundDetection.setEnabled(False)
            self.ui.buttonStopDetection.setEnabled(False)
            self.ui.buttonTurnTable.setEnabled(False)

    def _set_depth_add(self, state):
        """设置是否叠加深度图像"""
        self.is_depth_add = state == Qt.CheckState.Checked.value

    def _show_pic_timer_func(self):
        """定时更新图像显示"""
        # 获取彩色图像和深度图像
        color_image = self.cam_control.get_color_frame()
        if self.is_depth_add:
            depth_image = self.cam_control.get_depth_frame()
        else:
            depth_image = self.cam_control.get_depth_raw_frame()

        # 显示原始图像
        if color_image is not None:
            show_pic_in_label(self.ui.labelRawImage, color_image)

        # 显示深度图像
        if depth_image is not None:
            show_pic_in_label(self.ui.labelDepthImage, depth_image)

        # 如果检测已启动，进行目标检测和测量
        if self._is_detect_started and color_image is not None:
            with CustomTimer("处理图像"):
                success, result_image, self.bolt_dict, self.spacer_dict = self._process_image(
                    color_image
                )

            if not success:
                show_pic_in_label(self.ui.labelResultImage, color_image)
                return
                
            self._output_results(self.best_bolt, self.best_spacer)

            # 显示检测结果图像
            show_pic_in_label(self.ui.labelResultImage, result_image)

            # 更新FPS
            if self.model:
                timecost = self.model.get_predict_timecost()
                if self._fps_queue.full():
                    self._fps_queue.get()
                self._fps_queue.put(1000 / (timecost["inference"]))
                self.fps = sum(self._fps_queue.queue) / self._fps_queue.qsize()
                self.ui.labelFPS.setText(f"FPS: {self.fps:.2f}")
        else:
            # 未启动检测时显示彩色图像
            if color_image is not None:
                show_pic_in_label(self.ui.labelResultImage, color_image)
    def calculate_distance_variance_np(self,table_corners):
        """
        使用numpy计算四边形相邻顶点距离的方差
    
        参数:
        table_corners: 包含四边形四个顶点坐标的字典，键为'top_left', 'top_right', 
                      'bottom_right', 'bottom_left'，值为包含x,y坐标的数组或元组
    
        返回:
            相邻顶点距离的方差
        """
        # 定义顶点顺序，确保相邻关系
        order = ['top_left', 'top_right', 'bottom_right', 'bottom_left', 'top_left']
    
        # 提取坐标并转换为numpy数组
        coords = np.array([table_corners[key] for key in order])
    
        # 计算相邻顶点的坐标差（向量）
        diffs = coords[1:] - coords[:-1]
    
        # 计算每个相邻顶点对的距离（欧氏距离）
        distances = np.linalg.norm(diffs, axis=1)
    
        # 计算方差
        variance = np.var(distances)
    
        # 输出结果
        print(f"相邻顶点距离: {distances}")
        print(f"距离的方差: {variance}")
    
        return variance
    def _process_image(self, image):
        """
        处理图像，进行目标检测和测量

        Args:
            image: 输入图像

        Returns:
            成功标志，结果图像，螺栓字典，垫片字典
        """
        # 目标检测
        self.model.predict(image)
        ret = self.model.results

        # 获取检测结果
        boxes = ret[0].boxes
        if (ret[0].boxes is None) or (len(ret[0].boxes) == 0):
            print("未检测到目标")
            return False, image, {}, {}
        
        xyxys = boxes.xyxy  # 格式为(x1, y1, x2, y2)
        masks_xy = ret[0].masks.xy if hasattr(ret[0], "masks") else None

        # 如果没有掩膜数据，则无法进行后续处理
        if masks_xy is None:
            print("警告: 没有掩膜数据，无法进行测量")
            return False, image, {}, {}

        result_image = image.copy()

        table_corners = None
        # 检测桌面并进行透视变换
        if self.perspective_matrix is None:
            self.cam_control.is_pcd_output = True
            pcd = self.cam_control.get_pcd_color_frame()
            distance_variance = 10000000
            distance_variance_k = -1
            table_corners_use = None
            perspective_matrix_use = None 
            for k in range(120, 201, 1) :
                success, table_corners, perspective_matrix = (
                    self.table_detector.find_square_table(image, threshold=k)
                )
                if success:
                    variance = self.calculate_distance_variance_np(table_corners)
                    if distance_variance > variance:
                        distance_variance = variance
                        distance_variance_k = k
                        table_corners_use = table_corners
                        perspective_matrix_use = perspective_matrix
                        print(f"当前最小方差: {distance_variance}，阈值: {k}")
            # 如果方桌检测失败，使用原始图像
            if distance_variance_k == -1:
                print("未检测到方桌，使用原始图像")
                import numpy as np
                self.perspective_matrix = np.eye(3, dtype=np.float32)
            table_corners = table_corners_use
            self.perspective_matrix = perspective_matrix_use
            self.table_detector.find_square_table(image, threshold=distance_variance_k)
        import cv2
        warped_image = cv2.warpPerspective(
            image, self.perspective_matrix, (1000, 1000)
        )
       
        # 处理检测到的目标
        self.bolt_dict.clear()
        self.spacer_dict.clear()
        self.cnt_bolt.clear()
        self.cnt_spacer.clear()

        # 遍历所有检测到的目标
        for i in range(len(boxes.cls)):
            target_type = boxes.cls[i]
            target_id = i

            # 处理螺栓
            if target_type == 0 and masks_xy is not None:
        
                # 计算掩膜在透视变换后的坐标
                mask_xy_in_persp = self.object_measurement.cal_mask_in_perspective(
                    masks_xy[i], self.perspective_matrix
                )
                # 测量螺栓
                detected_object = self.object_measurement.measure_bolt(
                    target_id,  
                    mask_xy_in_persp,
                    warped_image,
                    table_type=self.table_type,
                )

                if detected_object is None:
                    continue

                # 更新螺栓测量结果
                if self.cnt_bolt[detected_object.target_id] > 0:
                    count = self.cnt_bolt[detected_object.target_id]
                    detected_object.goal_a = (
                        self.bolt_dict[detected_object.target_id].goal_a * count
                        + detected_object.goal_a
                    ) / (count + 1)
                    detected_object.goal_b = (
                        self.bolt_dict[detected_object.target_id].goal_b * count
                        + detected_object.goal_b
                    ) / (count + 1)

                self.bolt_dict[detected_object.target_id] = detected_object
                self.cnt_bolt[detected_object.target_id] += 1

                # 在结果图像上绘制边界框
                if detected_object.goal_c > 0:
                    import cv2
                    from utils.image_utils import draw_box_by_xyxy

                    result_image = draw_box_by_xyxy(result_image, boxes.xyxy[i])

            # 处理垫片
            elif target_type == 1 and masks_xy is not None:
                # 计算边界框和掩膜在透视变换后的坐标
                xyxy_persp = self.object_measurement.cal_box_in_perspective(
                    xyxys[i].numpy(), self.perspective_matrix
                )
                mask_xy_in_persp = self.object_measurement.cal_mask_in_perspective(
                    masks_xy[i], self.perspective_matrix
                )
                # 测量垫片
                detected_object = self.object_measurement.measure_spacer(
                    target_id,  
                    xyxy_persp,
                    mask_xy_in_persp,
                    warped_image,
                    table_type=self.table_type,
                )

                if detected_object is None:
                    continue

                # 更新垫片测量结果（取平均值）
                if self.cnt_spacer[detected_object.target_id] > 0:
                    count = self.cnt_spacer[detected_object.target_id]
                    detected_object.goal_a = (
                        self.spacer_dict[detected_object.target_id].goal_a * count
                        + detected_object.goal_a
                    ) / (count + 1)
                    detected_object.goal_b = (
                        self.spacer_dict[detected_object.target_id].goal_b * count
                        + detected_object.goal_b
                    ) / (count + 1)

                self.spacer_dict[detected_object.target_id] = detected_object
                self.cnt_spacer[detected_object.target_id] += 1

                # 在结果图像上绘制边界框
                if detected_object.goal_c > 0:
                    import cv2
                    from utils.image_utils import draw_box_by_xyxy

                    result_image = draw_box_by_xyxy(result_image, boxes.xyxy[i])

        # 更新最佳检测结果
        total_objects = len(self.bolt_dict) + len(self.spacer_dict)
        if total_objects > self.max_detect_num:
            self.max_detect_num = total_objects
            self.best_bolt = self.bolt_dict.copy()
            self.best_spacer = self.spacer_dict.copy()

        return True, result_image, self.bolt_dict, self.spacer_dict

    def _output_results(self, bolt_dict, spacer_dict):
        """
        输出检测结果

        Args:
            bolt_dict: 螺栓字典
            spacer_dict: 垫片字典
        """
        if not bolt_dict and not spacer_dict:
            return
        # 生成结果文本
        data_lines = []

        # 添加螺栓数据
        for bolt in bolt_dict.values():
            if bolt.goal_c == 0:
                continue
            data_line = f"Goal_ID={bolt.class_id};Goal_A={bolt.goal_a:.1f};Goal_B={bolt.goal_b:.1f};Goal_C={bolt.goal_c}"
            data_lines.append(data_line)

        # 添加垫片数据
        for spacer in spacer_dict.values():
            if spacer.goal_c == 0:
                continue
            data_line = f"Goal_ID={spacer.class_id};Goal_A={spacer.goal_a:.1f};Goal_B={spacer.goal_b:.1f};Goal_C={spacer.goal_c}"
            data_lines.append(data_line)

        # 更新结果列表
        self.result_list_model.setStringList(data_lines)

        # 将结果写入文件
        with open(self.result_file_path, "w") as file:
            file.write("START\n")
            for bolt in bolt_dict.values():
                if bolt.goal_c == 0:
                    continue
                file.write(
                    f"Goal_ID={bolt.class_id};Goal_A={bolt.goal_a:.1f};Goal_B={bolt.goal_b:.1f};Goal_C={bolt.goal_c}\n"
                )
            for spacer in spacer_dict.values():
                if spacer.goal_c == 0:
                    continue
                file.write(
                    f"Goal_ID={spacer.class_id};Goal_A={spacer.goal_a:.1f};Goal_B={spacer.goal_b:.1f};Goal_C={spacer.goal_c}\n"
                )
            file.write("END")

    def _start_square_detection(self):
        """启动第1轮检测"""
        self.perspective_matrix = None
        self.max_detect_num = 0
        self.best_bolt = None
        self.best_spacer = None
        self._is_detect_started = True
        self.table_type = 0

        # 更新UI状态
        self.ui.buttonStartSquareDetection.setEnabled(False)
        self.ui.buttonStartRoundDetection.setEnabled(False)
        self.ui.buttonStopDetection.setEnabled(True)
        self.ui.labelStatus.setText("状态: 第一轮检测中")

        # 连接裁判盒并发送队伍信息
        self.communicator.connect()
        self.communicator.send_data(0, "TAGEye")

        # 设置自动停止定时器（10秒后自动停止检测）
        QTimer.singleShot(10000, self._stop_detection)

    def _start_round_detection(self):
        """启动第2轮检测"""
        self.perspective_matrix = None
        self.max_detect_num = 0
        self.best_bolt = None
        self.best_spacer = None
        self._is_detect_started = True
        self.table_type = 1

        # 更新UI状态
        self.ui.buttonStartSquareDetection.setEnabled(False)
        self.ui.buttonStartRoundDetection.setEnabled(False)
        self.ui.buttonStopDetection.setEnabled(True)
        self.ui.labelStatus.setText("状态: 第二轮检测中")

        # 连接裁判盒并发送队伍信息
        self.communicator.connect()
        self.communicator.send_data(0, "TAGEye")

        # 设置自动停止定时器（10秒后自动停止检测）
        QTimer.singleShot(10000, self._stop_detection)

    def _stop_detection(self):
        """停止检测"""
        self._is_detect_started = False

        # 更新UI状态
        self.ui.buttonStartSquareDetection.setEnabled(True)
        self.ui.buttonStartRoundDetection.setEnabled(True)
        self.ui.buttonStopDetection.setEnabled(False)
        self.ui.labelStatus.setText("状态: 检测完成")

        # 发送结果给裁判盒
        self._send_results()

    def _send_results(self):
        """发送检测结果给裁判盒"""
        if self.communicator:
            self.communicator.send_file_content(self.result_file_path)
            print("成功发送结果文件")

    def _turn_table(self):
        """转动转台"""
        print("转动转台功能暂不可用！")
            
    def close_application(self):
        """关闭应用程序的清理工作"""
        if self.cam_control:
            if self.cam_control.auto_update_flag:
                self.cam_control.stop_update_frame()
            self.cam_control.close()

        if self.communicator:
            self.communicator.disconnect()
