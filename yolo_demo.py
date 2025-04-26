import cv2
import os
from src.detection.detect_model import DetectModel


def main():
    # 打开默认摄像头
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    # 加载YOLO模型（请根据实际路径调整）
    model_path = os.path.join(os.getcwd(), "yolov8", "best.pt")
    model = DetectModel(model_path)
    if model.model is None:
        print("模型加载失败，退出")
        return

    cv2.namedWindow("YOLO Demo", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 预测并获取结果图像
        model.predict(frame)
        result_img = model.get_predict_pic()
        if result_img is None:
            result_img = frame

        # 显示
        cv2.imshow("YOLO Demo", result_img)
        # 按 ESC 键退出
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
