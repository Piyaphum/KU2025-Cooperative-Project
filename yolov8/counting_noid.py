import cv2
import torch
import pathlib
from pathlib import Path
import numpy as np
from ultralytics import YOLO
# from filterpy.kalman import KalmanFilter
pathlib.PosixPath = pathlib.WindowsPath
model = YOLO("bestyolov8.pt")
object_tracker = {}
counted_ids = set()
person_state = {}
# from deep_sort_realtime.deepsort_tracker import DeepSort
from random import randint
import time
import cvzone
count_in = 0
count_out = 0
people_in = 0
people_out = 0
#input_video_path = 'copy_7F897CDD-D22E-41E2-B919-453C65409AF5.mov'  # ใส่ path ของวิดีโอที่ต้องการตรวจจับ
input_video_path = 'TEST_VIEW_2.mp4'  # ใส่ path ของวิดีโอที่ต้องการตรวจจับ
#output_video_path = 'head_count_1_1_DeepSort.mp4'  # ชื่อไฟล์วิดีโอผลลัพธ์
output_video_path = 'test_NOID.mp4'
cap = cv2.VideoCapture(input_video_path)

# ตรวจสอบว่ากำลังโหลดวิดีโอสำเร็จ
if not cap.isOpened():
    print("ไม่สามารถเปิดวิดีโอได้")
    exit()

# กำหนดการตั้งค่าของวิดีโอเอาต์พุต
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # ใช้โค้ดสำหรับเขียนไฟล์ MP4
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
line_position = 300  
# zone_red = (0, (height //2)+300, width,(height//2)+400)  # พื้นที่สีแดง
# zone_green = (0, height - 50, width, (height//2)+350)  # พื้นที่สีเขียว
enter_zone = {}  # คนที่เข้าโซนแรก
exit_zone = {}   # คนที่เข้าโซนที่สอง
zone_red=[(0,(height//2)+200),(0,(height //2)+300),(width,(height//2)+300),(width,(height//2)+200)]
zone_green=[(0,(height//2)+350),(0,height - 50),(width,height - 50),(width,(height//2)+350)]
status = {}
object_in_roi_1 = False
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_0 = frame.copy()
    results = model.predict(frame,conf=0.4,iou=0.45,verbose=False) 
    boxes = results[0].boxes.xyxy.tolist()
    classes = results[0].boxes.cls.tolist()
    names = results[0].names
    confidences = results[0].boxes.conf.tolist()
    
    # cv2.rectangle(frame, zone_red[:2], zone_red[2:], (0, 0, 255), 2)  # สีแดง
    # cv2.rectangle(frame, zone_green[:2], zone_green[2:], (0, 255, 0), 2)  # สีเขียว
    for box , cls , conf in zip(boxes,classes,confidences):
        x1,y1,x2,y2 = map(int,box)
        if names[int(cls)] == "head_human":  # 
            cx , cy = (x1 + x2) // 2 , (y1+y2) // 2
            cvzone.cornerRect(frame, (x1, y1, x2 - x1, y2 - y1), l=10, rt=2)
            cvzone.putTextRect(frame, f"Person {conf:.2f}", (x1, y1 - 10), scale=1, thickness=1)
            if cy < line_position - 10:
                count_in +=1
            elif cy > line_position + 10:
                count_out+=1
            cv2.circle(frame, (cx, cy), 5, (255, 255, 255), -1)
            result_red = cv2.pointPolygonTest(np.array(zone_red, np.int32), (cx, cy), False)
            if result_red >= 0:
                enter_zone[(cx, cy)] = True  # บันทึกว่าคนเข้าโซนแดง
            
            # ถ้าคนที่อยู่ในโซนแดงก่อนหน้านี้ ข้ามไปโซนเขียว → นับ "เข้า"
            result_green = cv2.pointPolygonTest(np.array(zone_green, np.int32), (cx, cy), False)
            if result_green >= 0 and (cx, cy) in enter_zone:
                counter_in += 1  # เพิ่มจำนวนคนเข้า
                del enter_zone[(cx, cy)]  # ลบออกจากรายการ

            # เช็คว่าอยู่ในพื้นที่สีเขียวหรือไม่
            if result_green >= 0:
                exit_zone[(cx, cy)] = True  # บันทึกว่าคนเข้าโซนเขียว

            # ถ้าคนที่อยู่ในโซนเขียวก่อนหน้านี้ ข้ามไปโซนแดง → นับ "ออก"
            if result_red >= 0 and (cx, cy) in exit_zone:
                counter_out += 1  # เพิ่มจำนวนคนออก
                del exit_zone[(cx, cy)]  # ลบออกจากรายการ
    cv2.polylines(frame,[np.array(zone_green,np.int32)],True,(0,255,0),2) 
    cv2.polylines(frame,[np.array(zone_red,np.int32)],True,(0,0,255),2) 
    cvzone.putTextRect(frame, f"IN line: {count_in}", (50, 150), scale=2, thickness=2, colorR=(0, 255, 0))
    cvzone.putTextRect(frame, f"OUT line: {count_out}", (50, 200), scale=2, thickness=2, colorR=(0, 0, 255))
    cvzone.putTextRect(frame, f"IN Zone: {people_in}", (50, 50), scale=2, thickness=2, colorR=(0, 255, 0))
    cvzone.putTextRect(frame, f"OUT Zone: {people_out}", (50, 100), scale=2, thickness=2, colorR=(0, 0, 255))
    out.write(frame)

cap.release()
out.release()
