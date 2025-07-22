import cv2
#  测试本地摄像头是否可用，便于调试
def check_available_cameras(max_cameras=10):
    available_cameras = []
    for i in range(max_cameras):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available_cameras.append(i)
            cap.release()
    return available_cameras

cameras = check_available_cameras()
print(f"可用摄像头索引: {cameras}")