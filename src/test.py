from ultralytics import YOLO
model = YOLO('yolo11m.pt')
print(model.model)