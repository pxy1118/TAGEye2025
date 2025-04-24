from ultralytics import YOLO

# Load a model
model = YOLO('/home/nvidia/codeDir/robocup/TAGEye/yolov8/round_table/best.pt')  # load a custom trained

# Export the model
model.export(format='engine',half=True,simplify=True)