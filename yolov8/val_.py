from ultralytics import YOLO

model = YOLO("bestyolov8.pt")  # โหลดโมเดล
metrics = model.val()  # ประเมินค่า mAP ใหม่
print(metrics)  # แสดงผลลัพธ์ mAP
