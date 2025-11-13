# quick_infer_pt.py
from ultralytics import YOLO
import cv2

model = YOLO('runs/detect/aero_yolov8n_mps2/weights/best.pt')
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    res = model(frame, imgsz=640)[0]
    out = res.plot()  # draws boxes + labels
    cv2.imshow('YOLOv8 (PT)', out)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
