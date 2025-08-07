import cv2
import os
import uuid
from ultralytics import YOLO  # 直接使用ultralytics的YOLO库

def crop_detected_objects(image_path, model_path="yolov8//round_table/best1.pt", output_dir="cropped_objects"):
    """
    识别图片中的目标并截取每个目标区域保存
    
    参数:
        image_path: 输入图片路径
        model_path: YOLO模型文件路径
        output_dir: 截取后图片的保存目录
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载图片
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取图片: {image_path}")
        return
    
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        return
    
    # 加载YOLO模型
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"模型加载失败: {str(e)}")
        return
    
    # 进行预测
    results = model(image)
    
    # 从预测结果中提取边界框信息
    boxes = []
    for result in results:
        # 遍历每个检测到的目标
        for box in result.boxes:
            # 提取坐标 (x1, y1, x2, y2)
            xyxy = box.xyxy[0].tolist()  # 获取边界框坐标
            # 提取置信度
            confidence = box.conf[0].item()
            # 提取类别ID并转换为类别名称
            class_id = int(box.cls[0].item())
            class_name = model.names[class_id] if hasattr(model, 'names') else f"class_{class_id}"
            
            boxes.append((xyxy[0], xyxy[1], xyxy[2], xyxy[3], class_name, confidence))
    
    if not boxes:
        print("未检测到任何目标")
        return
    
    # 遍历所有检测到的边界框并截取
    for i, box in enumerate(boxes):
        x1, y1, x2, y2, class_name, confidence = box
        
        # 确保坐标为整数
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        
        # 防止坐标超出图片范围
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)
        
        # 截取目标区域
        cropped = image[y1:y2, x1:x2]
        
        if cropped.size == 0:
            print(f"跳过无效的边界框: {box}")
            continue
        
        # 生成唯一的文件名
        unique_id = str(uuid.uuid4())[:8]
        filename = f"{class_name}_{i}_{unique_id}_{confidence:.2f}.jpg"
        output_path = os.path.join(output_dir, filename)
        
        # 保存截取的图片
        cv2.imwrite(output_path, cropped)
        print(f"已保存: {output_path}")
    
    # 保存带有检测框的原图
    result_img = results[0].plot()  # 使用YOLO自带的绘图功能
    result_path = os.path.join(output_dir, "detection_result.jpg")
    cv2.imwrite(result_path, result_img)
    print(f"已保存检测结果图: {result_path}")

def main():
    # 输入图片路径
    input_image = "test_image.jpg"  # 替换为你的图片路径
    
    if not os.path.exists(input_image):
        print(f"图片不存在: {input_image}")
        return
    
    # 调用函数进行处理
    crop_detected_objects(input_image)

if __name__ == "__main__":
    main()
    