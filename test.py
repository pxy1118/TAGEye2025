import pytest
import numpy as np
from src.detection.detect_model import DetectModel


@pytest.fixture(scope="module")
def dummy_image():
    # 创建一张黑色图像作为测试输入
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_detect_model_predict(dummy_image):
    # 使用yolov8权重文件进行测试，确保路径正确
    model_path = "yolov8/best.pt"
    model = DetectModel(model_path)
    # 模型应加载成功
    assert model.model is not None, "模型加载失败"
    # 进行预测
    results = model.predict(dummy_image)
    assert results is not None, "预测返回 None"
    # 检查返回的预测结果包含 boxes 属性
    assert hasattr(results[0], "boxes"), "预测结果中缺少 boxes"
