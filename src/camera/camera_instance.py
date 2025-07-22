"""
相机控制模块
用于管理奥比中光深度相机的图像获取和处理，或从视频文件读取帧
"""

import cv2
import numpy as np
from threading import Thread
from collections import deque
import sys
import os
import time

# 导入工作目录到Python路径，确保能正确导入orbbecLibs
sys.path.append(os.path.join(os.path.dirname(__file__), "../../"))

try:
    from orbbecLibs.pyorbbecsdk import Pipeline, Config, FrameSet
    from orbbecLibs.pyorbbecsdk import OBSensorType, OBAlignMode, OBFormat, OBPropertyID
    from orbbecLibs.utils import frame_to_bgr_image
except ImportError:
    print("警告: 无法导入奥比中光SDK，请确保已正确安装SDK")


class CameraInstance:
    """奥比中光深度相机控制类或视频播放器类"""

    def __init__(self, video_config=None) -> None:
        """
        初始化相机控制实例

        Args:
            video_config: 视频配置字典，如果提供则启用视频模式
        """
        # 确保这些属性始终存在，避免后续调用缺失
        self.pipeline = None
        self.device = None
        self.config = None
        self.video_mode = False
        self.video_path = None
        self.video_loop = True
        self.cap = None

        self._queue_max_len = 2
        self._depth_image_queue = deque(maxlen=self._queue_max_len)
        self._depth_raw_image_queue = deque(maxlen=self._queue_max_len)
        self._depth_data_queue = deque(maxlen=self._queue_max_len)
        self._color_image_queue = deque(maxlen=self._queue_max_len)
        self._pcd_color_image_queue = deque(maxlen=self._queue_max_len)

        self.auto_update_flag = False  # 是否自动更新图像
        self.is_pcd_output = False  # 是否输出点云

        # 检查是否使用视频模式
        if video_config and video_config.get("enabled", False):
            self.video_mode = True
            self.video_path = video_config.get("video_path", "")
            self.video_loop = video_config.get("loop", True)

            # 检查视频文件是否存在
            if not os.path.isfile(
                os.path.join(os.path.dirname(__file__), "../../", self.video_path)
            ):
                print(f"警告: 视频文件不存在: {self.video_path}")
                self.video_mode = False
            else:
                self.cap = cv2.VideoCapture(
                    os.path.join(os.path.dirname(__file__), "../../", self.video_path)
                )
                if not self.cap.isOpened():
                    print(f"警告: 无法打开视频文件: {self.video_path}")
                    self.video_mode = False
                else:
                    print(f"成功启用视频模式: {self.video_path}")
                    return

        # 如果不是视频模式，则初始化相机
        try:
            self.pipeline = Pipeline()
            self.device = self.pipeline.get_device()
            self.config = Config()

            # 设置自动曝光
            self.device.set_bool_property(
                OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, True
            )

            # 配置彩色相机流
            profile_list = self.pipeline.get_stream_profile_list(
                OBSensorType.COLOR_SENSOR
            )
            color_profile = profile_list.get_video_stream_profile(
                640, 480, OBFormat.RGB, 30
            )
            self.config.enable_stream(color_profile)

            # 配置深度相机流
            profile_list = self.pipeline.get_stream_profile_list(
                OBSensorType.DEPTH_SENSOR
            )
            assert profile_list is not None
            depth_profile = profile_list.get_video_stream_profile(
                640, 0, OBFormat.Y16, 30
            )
            assert depth_profile is not None
            self.config.enable_stream(depth_profile)

            # 设置对齐模式
            self.config.set_align_mode(OBAlignMode.HW_MODE)

            # 启用帧同步
            try:
                self.pipeline.enable_frame_sync()
            except Exception as e:
                print(f"启用帧同步失败: {e}")

            # 启动流
            try:
                self.pipeline.start(self.config)
            except Exception as e:
                print(f"启动流失败: {e}")
                return

        except Exception as e:
            print(f"相机初始化失败: {e}")

        # 如果Orbbec相机未初始化，则回退到默认USB摄像头
        self.use_default_camera = False
        if self.pipeline is None and not self.video_mode:
            self.use_default_camera = True
            self.cap = cv2.VideoCapture(0)
            if self.cap.isOpened():
                print("使用默认摄像头")
            else:
                print("警告: 无法打开默认摄像头")

    def start_update_frame(self):
        """
        启动帧更新线程
        """
        # 如果是视频模式，启动视频更新线程
        if self.video_mode:
            self._update_video_thread = Thread(target=self._update_video_frame)
            self.auto_update_flag = True
            self._update_video_thread.start()
            return

        # 如果使用默认摄像头，启动默认摄像头更新线程
        if getattr(self, "use_default_camera", False):
            self._update_default_thread = Thread(target=self._update_default_camera)
            self.auto_update_flag = True
            self._update_default_thread.start()
            return
        # 如果Orbbec相机初始化失败，则不启动SDK更新线程
        if self.pipeline is None:
            print("相机未初始化或SDK导入失败，无法启动帧更新")
            return

        self._update_thread = Thread(target=self._update_frame)
        self.auto_update_flag = True
        self._update_thread.start()

    def stop_update_frame(self):
        """
        停止帧更新线程
        """
        # 视频模式停止
        if self.video_mode:
            self.auto_update_flag = False
            self._update_video_thread.join()
            self.cap.release()
            return

        # 默认摄像头停止
        if getattr(self, "use_default_camera", False):
            self.auto_update_flag = False
            self._update_default_thread.join()
            self.cap.release()
            return

        # Orbbec相机停止
        self.auto_update_flag = False
        if hasattr(self, "_update_thread"):
            self._update_thread.join()

    def _update_video_frame(self):
        """
        视频文件帧更新线程函数
        """
        while self.auto_update_flag:
            ret, frame = self.cap.read()
            if not ret:
                if self.video_loop:
                    # 如果启用循环播放，则重新开始
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self.cap.read()
                    if not ret:
                        break
                else:
                    # 如果不循环播放，则退出
                    break

            # 保存彩色图像
            if len(self._color_image_queue) >= self._queue_max_len:
                self._color_image_queue.popleft()
            self._color_image_queue.append(frame)

            # 模拟视频帧速率，避免过快播放
            time.sleep(0.03)  # 约30FPS

    def _update_default_camera(self):
        """
        默认摄像头帧更新线程函数
        """
        while self.auto_update_flag:
            ret, frame = self.cap.read()
            if not ret:
                continue
            # 保存彩色图像
            if len(self._color_image_queue) >= self._queue_max_len:
                self._color_image_queue.popleft()
            self._color_image_queue.append(frame)
            time.sleep(0.03)

    def _update_frame(self):
        """
        帧更新线程函数
        持续获取并处理相机帧
        """
        while self.auto_update_flag:
            try:
                # 等待相机帧
                frames: FrameSet = self.pipeline.wait_for_frames(100)
                if frames is None:
                    continue

                # 获取彩色帧
                color_frame = frames.get_color_frame()
                if color_frame is None:
                    continue

                # 转换为BGR格式图像
                color_image = frame_to_bgr_image(color_frame)
                if color_image is None:
                    print("图像转换失败")
                    continue

                # 获取深度帧
                depth_frame = frames.get_depth_frame()
                if depth_frame is None:
                    continue

                # 处理深度数据
                width = depth_frame.get_width()
                height = depth_frame.get_height()
                scale = depth_frame.get_depth_scale()

                depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
                depth_data = depth_data.reshape((height, width))
                depth_data = depth_data.astype(np.float32) * scale

                # 将深度数据归一化为可视图像
                depth_image = cv2.normalize(
                    depth_data, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
                )

                # 应用色彩映射
                depth_image = cv2.applyColorMap(depth_image, cv2.COLORMAP_JET)

                # 保存原始深度图像
                if len(self._depth_raw_image_queue) >= self._queue_max_len:
                    self._depth_raw_image_queue.popleft()
                self._depth_raw_image_queue.append(depth_image)

                # 叠加彩色图像和深度图像
                depth_image = cv2.addWeighted(color_image, 0.5, depth_image, 0.5, 0)

                # 如果需要，获取点云数据
                if self.is_pcd_output:
                    camera_param = self.pipeline.get_camera_param()
                    if len(self._pcd_color_image_queue) >= self._queue_max_len:
                        self._pcd_color_image_queue.popleft()
                    self._pcd_color_image_queue.append(
                        frames.get_color_point_cloud(camera_param)
                    )

                # 存储图像数据到队列
                if len(self._depth_image_queue) >= self._queue_max_len:
                    self._depth_image_queue.popleft()
                self._depth_image_queue.append(depth_image)

                if len(self._color_image_queue) >= self._queue_max_len:
                    self._color_image_queue.popleft()
                self._color_image_queue.append(color_image)

                if len(self._depth_data_queue) >= self._queue_max_len:
                    self._depth_data_queue.popleft()
                self._depth_data_queue.append(depth_data)

            except Exception as e:
                print(f"帧更新过程中发生错误: {e}")

    def get_exposure(self):
        """
        获取相机曝光值

        Returns:
            曝光值，如果失败则返回None
        """
        if self.video_mode:
            return None

        try:
            return self.device.get_int_property(OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT)
        except Exception:
            return None

    def set_exposure(self, exposure):
        """
        设置相机曝光值

        Args:
            exposure: 曝光值
        """
        if self.video_mode:
            return

        try:
            self.device.set_int_property(
                OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT, exposure
            )
        except Exception as e:
            print(f"设置曝光值失败: {e}")

    def get_gain(self):
        """
        获取相机增益值

        Returns:
            增益值，如果失败则返回None
        """
        if self.video_mode:
            return None

        try:
            return self.device.get_int_property(OBPropertyID.OB_PROP_COLOR_GAIN_INT)
        except Exception:
            return None

    def set_gain(self, gain):
        """
        设置相机增益值

        Args:
            gain: 增益值
        """
        if self.video_mode:
            return

        try:
            self.device.set_int_property(OBPropertyID.OB_PROP_COLOR_GAIN_INT, gain)
        except Exception as e:
            print(f"设置增益值失败: {e}")

    def get_depth_data(self):
        """
        获取最新的深度数据

        Returns:
            深度数据，如果队列为空则返回None
        """
        # 视频模式无深度信息
        if self.video_mode:
            return None

        try:
            return self._depth_data_queue[-1]
        except Exception:
            return None

    def get_color_frame(self):
        """
        获取最新的彩色图像

        Returns:
            彩色图像，如果队列为空则返回None
        """
        if self.video_mode or getattr(self, "use_default_camera", False):
            try:
                return self._color_image_queue[-1]
            except Exception:
                return None

        try:
            return self._color_image_queue[-1]
        except Exception:
            return None

    def get_depth_frame(self):
        """
        获取最新的深度图像（叠加了彩色图像）

        Returns:
            深度图像，如果队列为空则返回None
        """
        # 视频模式或默认摄像头无深度信息
        if self.video_mode or getattr(self, "use_default_camera", False):
            return None

        try:
            return self._depth_image_queue[-1]
        except Exception:
            return None

    def get_depth_raw_frame(self):
        """
        获取最新的原始深度图像

        Returns:
            原始深度图像，如果队列为空则返回None
        """
        # 视频模式或默认摄像头无深度信息
        if self.video_mode or getattr(self, "use_default_camera", False):
            return None

        try:
            return self._depth_raw_image_queue[-1]
        except Exception:
            return None

    def get_pcd_color_frame(self):
        """
        获取最新的带颜色点云数据

        Returns:
            点云数据，如果未启用点云输出或队列为空则返回None
        """
        # 视频模式或默认摄像头无点云信息
        if self.video_mode or getattr(self, "use_default_camera", False):
            return None

        if not self.is_pcd_output:
            return None
        try:
            return self._pcd_color_image_queue[-1]
        except Exception:
            return None

    def close(self):
        """
        关闭相机并释放资源
        """
        if self.video_mode and self.cap:
            self.cap.release()
            return

        if getattr(self, "use_default_camera", False) and self.cap:
            self.cap.release()
            return

        try:
            self.pipeline.stop()
        except Exception as e:
            print(f"关闭相机失败: {e}")
