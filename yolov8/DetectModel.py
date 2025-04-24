from typing_extensions import Buffer
from ultralytics import YOLO
import re


class DetectModel:
    def __init__(self, model_path: str):
        if model_path.endswith(".engine"):
            # self.model = YOLO(model_path, task="detect")  # load a custom model
            self.model = YOLO(model_path, task="segment")  # load a custom model
        else:
            self.model = YOLO(model_path)  # load a custom model
        self.results = None
        self.match_dict = {}

    def predict(self, image):
        self.results = self.model.predict(
            source=image, show=False, save=False, iou=0.8
        )  # predict on an image
        # return self.results

    def track(self, image):
        self.results = self.model.track(
            source=image, persist=True, iou=0.6, tracker=r"/home/nvidia/codeDir/robocup/TAGEye/yolov8/botsort.yaml"
        )

    def get_predict_pic(self):
        if self.results is None:
            return None
        return self.results[0].plot()

    def get_predict_timecost(self):
        if self.results is None:
            return None
        return self.results[0].speed

    def get_predict_result(self):
        if self.results is None:
            return None
        s = self.results[0].verbose()

        matches = re.findall(r"(\d+)\s+([\w]+)", s)

        for match in matches:
            number = match[0]
            string = match[1]
            string = re.sub(r"s$", "", string)  # 删除字符串末尾的 "s"
            if number in self.match_dict:
                self.match_dict[number].append(string)
            else:
                self.match_dict[number] = [string]

        return self.match_dict

    def clear_match_dict(self):
        self.match_dict.clear()


if __name__ == "__main__":
    import cv2

    model = DetectModel("./yolov8/best2.engine")
    image = cv2.imread("/home/nvidia/codeDir/test1/Data_1_color.jpg")
    model.predict(image)
    img_ret = model.get_predict_pic()
    cv2.imshow("ret", img_ret)
    cv2.waitKey()
