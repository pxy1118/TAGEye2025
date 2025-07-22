import cv2

# 背景分割演示,未应用

def main():
    # 打开默认摄像头
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    # 创建背景减法器
    backSub = cv2.createBackgroundSubtractorMOG2(
        history=500, varThreshold=16, detectShadows=False
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 计算前景掩码
        fgMask = backSub.apply(frame)

        # 去噪和闭操作
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_OPEN, kernel)

        # 提取分割结果
        segmented = cv2.bitwise_and(frame, frame, mask=fgMask)

        # 显示结果
        cv2.imshow("原始", frame)
        cv2.imshow("前景掩码", fgMask)
        cv2.imshow("分割结果", segmented)

        # 按 ESC 键退出
        if cv2.waitKey(30) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
