from .pyorbbecsdk import Pipeline, Config, FrameSet
from .pyorbbecsdk import OBSensorType, OBAlignMode, OBFormat, OBPropertyID
from .utils import frame_to_bgr_image
import cv2
import numpy as np
from threading import Thread
from collections import deque


class CameraInstance:
    def __init__(self) -> None:
        self._queue_max_len = 2
        self._depth_image_queue = deque(maxlen=self._queue_max_len)
        self._depth_raw_image_queue = deque(maxlen=self._queue_max_len)
        self._depth_data_queue = deque(maxlen=self._queue_max_len)
        self._color_image_queue = deque(maxlen=self._queue_max_len)
        self._pcd_color_image_queue = deque(maxlen=self._queue_max_len)

        self.auto_update_flag = False  # 是否自动更新图像
        self.is_pcd_output = False  # 是否输出点云

        self.pipeline = Pipeline()
        self.device = self.pipeline.get_device()
        self.config = Config()

        self.device.set_bool_property(
            OBPropertyID.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, True
        )

        try:
            profile_list = self.pipeline.get_stream_profile_list(
                OBSensorType.COLOR_SENSOR
            )
            color_profile = profile_list.get_video_stream_profile(
                1920, 0, OBFormat.RGB, 30
            )
            self.config.enable_stream(color_profile)
            profile_list = self.pipeline.get_stream_profile_list(
                OBSensorType.DEPTH_SENSOR
            )
            assert profile_list is not None
            depth_profile = profile_list.get_video_stream_profile(
                640, 0, OBFormat.Y16, 30
            )
            assert depth_profile is not None
            self.config.enable_stream(depth_profile)
        except Exception as e:
            print(e)
            return
        self.config.set_align_mode(OBAlignMode.HW_MODE)

        try:
            self.pipeline.enable_frame_sync()
        except Exception as e:
            print(e)
        try:
            self.pipeline.start(self.config)
        except Exception as e:
            print(e)
            return

    def start_update_frame(self):
        self._update_thread = Thread(target=self._update_frame)
        self.auto_update_flag = True
        self._update_thread.start()

    def stop_update_frame(self):
        self.auto_update_flag = False
        self._update_thread.join()

    def _update_frame(self):
        while self.auto_update_flag:
            frames: FrameSet = self.pipeline.wait_for_frames(100)
            if frames is None:
                continue
            color_frame = frames.get_color_frame()
            if color_frame is None:
                continue
            # covert to RGB format
            color_image = frame_to_bgr_image(color_frame)
            if color_image is None:
                print("failed to convert frame to image")
                continue
            depth_frame = frames.get_depth_frame()
            if depth_frame is None:
                continue

            width = depth_frame.get_width()
            height = depth_frame.get_height()
            scale = depth_frame.get_depth_scale()

            depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16)
            depth_data = depth_data.reshape((height, width))
            depth_data = depth_data.astype(np.float32) * scale
            depth_image = cv2.normalize(
                depth_data, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
            )
            depth_image = cv2.applyColorMap(depth_image, cv2.COLORMAP_JET)

            # overlay color image on depth image
            if len(self._depth_raw_image_queue) >= self._queue_max_len:
                self._depth_raw_image_queue.popleft()
            self._depth_raw_image_queue.append(depth_image)

            depth_image = cv2.addWeighted(color_image, 0.5, depth_image, 0.5, 0)

            if self.is_pcd_output:
                camera_param = self.pipeline.get_camera_param()
                if len(self._pcd_color_image_queue) >= self._queue_max_len:
                    self._pcd_color_image_queue.popleft()
                self._pcd_color_image_queue.append(
                    frames.get_color_point_cloud(camera_param)
                )

            if len(self._depth_image_queue) >= self._queue_max_len:
                self._depth_image_queue.popleft()
            self._depth_image_queue.append(depth_image)
            if len(self._color_image_queue) >= self._queue_max_len:
                self._color_image_queue.popleft()
            self._color_image_queue.append(color_image)
            if len(self._depth_data_queue) >= self._queue_max_len:
                self._depth_data_queue.popleft()
            self._depth_data_queue.append(depth_data)

    def get_exposure(self):
        try:
            return self.device.get_int_property(OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT)
        except Exception:
            return None

    def set_exposure(self, exposure):
        self.device.set_int_property(OBPropertyID.OB_PROP_COLOR_EXPOSURE_INT, exposure)

    def get_gain(self):
        try:
            return self.device.get_int_property(OBPropertyID.OB_PROP_COLOR_GAIN_INT)
        except Exception:
            return None

    def set_gain(self, gain):
        self.device.set_int_property(OBPropertyID.OB_PROP_COLOR_GAIN_INT, gain)

    def get_depth_data(self):
        try:
            return self._depth_data_queue[-1]
        except Exception:
            return None

    def get_color_frame(self):
        try:
            return self._color_image_queue[-1]
        except Exception:
            return None

    def get_depth_frame(self):
        try:
            return self._depth_image_queue[-1]
        except Exception:
            return None

    def get_depth_raw_frame(self):
        try:
            return self._depth_raw_image_queue[-1]
        except Exception:
            return None

    def get_pcd_color_frame(self):
        if not self.is_pcd_output:
            return None
        try:
            return self._pcd_color_image_queue[-1]
        except Exception:
            return None

    def close(self):
        self.pipeline.stop()
