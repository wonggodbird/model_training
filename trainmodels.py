from ultralytics import YOLO

model = YOLO("yolo11n-cls.pt")

model.train(
    data="dataset",
    epochs=20,
    imgsz=224
)