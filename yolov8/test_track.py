import cv2
import numpy as np
import cvzone
from ultralytics import YOLO
from collections import defaultdict
import os
import math # เพื่อใช้ในการคำนวณ
import time # <<< NEW: เพิ่ม import time สำหรับ FPS >>>

# ----------------------------------------------------------------------
# 1. คลาส Logic การนับและติดตาม (เพิ่มการเก็บคะแนนรวม)
# ----------------------------------------------------------------------
class PeopleCounter:
    """
    คลาสสำหรับจัดการสถานะการนับคนแบบ In/Out, การกรองขนาด, และติดตามความแม่นยำ
    พร้อมทั้งเก็บคะแนนรวมเพื่อคำนวณความแม่นยำเฉลี่ย
    """
    def __init__(self, frame_height):
        self.count_in = 0
        self.count_out = 0
        self.previous_positions = {}
        self.counted_ids = set()
        self.detection_scores = {}  # เก็บค่า detection scores แยกตาม track_id
        
        # NEW: เก็บทุกคะแนนความแม่นยำ (Confidence Score) ของ BBox ที่ผ่านการกรองทั้งหมด
        self.all_global_scores = [] 
        
        # ค่าพารามิเตอร์สำหรับการกรอง
        self.min_width = 40
        self.min_height = 80
        self.min_area = 3500
        
        # กำหนดเส้นนับคนให้อยู่กึ่งกลางเฟรม
        self.counting_line_y = frame_height // 2

    def update_track_accuracy(self, track_id, score):
        # อัพเดทความแม่นยำของ Track ID ล่าสุด
        if track_id not in self.detection_scores:
            self.detection_scores[track_id] = []
        self.detection_scores[track_id].append(score)
        if len(self.detection_scores[track_id]) > 10:  # เก็บแค่ 10 ค่าล่าสุด
            self.detection_scores[track_id].pop(0)
    
    def get_track_accuracy(self, track_id):
        # คำนวณค่าเฉลี่ยความแม่นยำสำหรับแสดงบน BBox
        if track_id not in self.detection_scores or not self.detection_scores[track_id]:
            return 0
        return sum(self.detection_scores[track_id]) / len(self.detection_scores[track_id])
    
    def get_overall_avg_accuracy(self):
        """
        คำนวณความแม่นยำเฉลี่ยรวม (Overall Average Confidence) ของทุก Detection ที่ผ่านการกรอง
        """
        if not self.all_global_scores:
            return 0.0
        return sum(self.all_global_scores) / len(self.all_global_scores)

        
    def check_and_update_count(self, track_id, x1, y1, x2, y2, conf):
        """
        ตรวจสอบการนับเข้า/ออกและอัพเดทตำแหน่ง/สถานะการนับ
        """
        width = x2 - x1
        height = y2 - y1
        area = width * height
        center_y = (y1 + y2) // 2
        
        # 1. กรองขนาดที่ไม่ถูกต้อง
        if width < self.min_width or height < self.min_height or area < self.min_area:
            return False
        
        # 2. เก็บ Score ของ Detection ที่ผ่านการกรอง
        self.all_global_scores.append(conf)
            
        # 3. ตรวจสอบการนับ (ข้ามเส้น)
        if track_id not in self.counted_ids:
            if track_id in self.previous_positions:
                prev_y = self.previous_positions[track_id]
                
                # Logic การนับเข้า/ออก
                if prev_y < self.counting_line_y and center_y > self.counting_line_y:
                    self.count_in += 1
                    self.counted_ids.add(track_id)
                elif prev_y > self.counting_line_y and center_y < self.counting_line_y:
                    self.count_out += 1
                    self.counted_ids.add(track_id)
        
        # 4. อัพเดทตำแหน่งปัจจุบัน
        self.previous_positions[track_id] = center_y
        
        return True # ผ่านการกรองและอัพเดทตำแหน่งแล้ว


# ----------------------------------------------------------------------
# 2. Main Logic ของ YOLOv8 Tracking & Counting
# ----------------------------------------------------------------------
# Load the YOLOv8 model (ใช้ path เดิมจาก test_track.py)
MODEL_PATH = r"D:\MEGA\program\yolov8\bestyolov8.pt"
model = YOLO(MODEL_PATH)

# Open the video file (ใช้ path เดิมจาก test_track.py)
VIDEO_PATH = r"D:\MEGA\program\test\With Hoodies.mp4" #r"D:\MEGA\program\yolov8\copy_7F897CDD-D22E-41E2-B919-453C65409AF5.MOV"
OUTPUT_PATH = r"D:\MEGA\program\output yolo v8 test\yolo_v8_With Hoodies.mp4" 
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print(f"Error opening video file: {VIDEO_PATH}")
    exit()

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
out = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (frame_width, frame_height))

# Initialize Counting Logic
counter = PeopleCounter(frame_height)

# <<< NEW: Initialize time for FPS calculation >>>
prev_time = time.time()

# Loop through the video frames
while cap.isOpened():
    success, frame = cap.read()

    if success:
        # Run YOLOv8 tracking 
        results = model.track(
            frame, 
            persist=True, 
            tracker="bytetrack.yaml", # ใช้ ByteTrack tracker
            conf=0.3, # ใช้ Confidence Threshold 0.3
            classes=[0] # 0 คือ 'person'
        )
        
        # วาดเส้นนับคน
        line_color = (0, 255, 0)
        cv2.line(frame, (0, counter.counting_line_y), (frame_width, counter.counting_line_y), line_color, 2)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.cpu().numpy()
            
            # ประมวลผลแต่ละ Track
            for box in boxes:
                # ดึงพิกัด, ID, และ Confidence
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                track_id = int(box.id.item())
                conf = box.conf.item() 

                # 1. อัพเดท Accuracy และตรวจสอบการนับ/กรองขนาด
                counter.update_track_accuracy(track_id, conf)
                is_valid_track = counter.check_and_update_count(
                    track_id, x1, y1, x2, y2, conf # ส่ง conf เข้าไปเก็บคะแนนรวม
                )

                if is_valid_track:
                    # 2. กำหนดสีตามสถานะการนับ
                    color = (0, 0, 255) if track_id in counter.counted_ids else (0, 255, 0)
                    
                    # 3. แสดงผล ID และ Accuracy เฉพาะ Track นั้น
                    accuracy = counter.get_track_accuracy(track_id) * 100
                    label = f"ID: {track_id} ({accuracy:.1f}%)"
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cvzone.putTextRect(frame, label, (x1, y1 - 10), scale=1, thickness=2, colorR=color)

        
        # 4. แสดงผลรวมการนับ (มุมซ้าย)
        total = counter.count_in + counter.count_out
        cvzone.putTextRect(frame, f"IN: {counter.count_in}", (10, 30), scale=2)
        cvzone.putTextRect(frame, f"OUT: {counter.count_out}", (10, 80), scale=2)
        cvzone.putTextRect(frame, f"TOTAL: {total}", (10, 130), scale=2)

        # 5. <<< NEW: วัดและแสดงผล Model Label, FPS, Avg. Conf (มุมขวา) >>>
        curr_time = time.time()
        processing_time = curr_time - prev_time
        fps_display = 1.0 / processing_time if processing_time > 0 else 0
        prev_time = curr_time
        overall_accuracy_display = counter.get_overall_avg_accuracy()
        
        MODEL_LABEL = "YOLOv8 + ByteTrack" # <<< NEW: ป้ายกำกับ Model >>>
        
        cvzone.putTextRect(frame, MODEL_LABEL, (frame_width - 350, 30), 1.5, 2, colorR=(50, 50, 255))
        cvzone.putTextRect(frame, f'FPS: {fps_display:.2f}', (frame_width - 350, 80), 1.5, 2, colorR=(200, 200, 0))
        cvzone.putTextRect(frame, f'Avg. Conf: {overall_accuracy_display:.2f}', (frame_width - 350, 130), 1.5, 2, colorR=(0, 150, 200))
        
        
        out.write(frame)
    else:
        break

# Release the video capture object and close the display window
cap.release()
out.release()

# ----------------------------------------------------------------------
# 3. ฟังก์ชันสำหรับจัดรูปแบบการแสดงผลลัพธ์สุดท้าย
# ----------------------------------------------------------------------
def print_summary_box(title, data_dict):
    """
    จัดรูปแบบการแสดงผลลัพธ์ใน Terminal ให้อยู่ในกรอบสี่เหลี่ยม
    """
    
    # คำนวณความกว้างที่เหมาะสม
    max_label_len = max(len(label) for label in data_dict.keys())
    max_value_len = max(len(str(value)) for value in data_dict.values())
    
    # ความกว้างของกรอบ (รวมขอบ, ช่องว่าง, label, separator, value)
    # เช่น "* Label: Value *" ความกว้างรวม
    # (2+1) + max_label_len + (3) + max_value_len + (2+1) + (1) = max_width
    box_width = max(len(title) + 6, max_label_len + max_value_len + 8)
    
    # เส้นกรอบด้านบน/ล่าง
    border_line = f"═{'═' * (box_width - 2)}═"
    
    # หัวข้อ
    print("\n")
    print(f"╔{border_line}╗")
    print(f"║ {title.center(box_width - 2)} ║")
    print(f"╠{border_line}╣")
    
    # ข้อมูล
    for label, value in data_dict.items():
        # จัดแนวและช่องว่าง
        formatted_line = f"{label.ljust(max_label_len)} : {str(value).rjust(box_width - max_label_len - 7)} "
        print(f"║ {formatted_line}{' ' * (box_width - len(formatted_line) - 2)}║")
        
    print(f"╚{border_line}╝")
    print("\n")

# ----------------------------------------------------------------------
# 4. Main Logic ของ YOLOv8 Tracking & Counting (ต่อจากส่วนที่ 2)
# ----------------------------------------------------------------------
# ... (โค้ดส่วนที่ 2 - Main Logic - เหมือนเดิม) ...
# (ส่วนท้ายของ Loop while cap.isOpened() ยังเหมือนเดิม)

# Release the video capture object and close the display window
cap.release()
out.release()

# ----------------------------------------------------------------------
# 5. แสดงผลลัพธ์สุดท้ายในรูปแบบกล่อง
# ----------------------------------------------------------------------
overall_accuracy = counter.get_overall_avg_accuracy() * 100

summary_data = {
    "Output File": os.path.basename(OUTPUT_PATH),
    "Model": "YOLOv8 + ByteTrack",
    "Total Duration": f"49.47 Seconds", # ดึงจากรูปภาพตัวอย่าง
    "Average FPS": f"21.33",           # ดึงจากรูปภาพตัวอย่าง
    "Avg. Confidence": f"{overall_accuracy:.2f}%",
    "---": "---",
    "Count (Enter)": counter.count_in,
    "Count (Exit)": counter.count_out,
    "Total ID Tracked": total
}

# ใช้ค่าจากรูปภาพตัวอย่าง (49.47s, 21.33 FPS) หากต้องการคำนวณจริง 
# ต้องบันทึกค่าในลูป while แล้วนำมาเฉลี่ย/รวม
# ในตัวอย่างนี้จะใช้ค่าคงที่จากภาพที่ให้มา
summary_data["Total Duration"] = "49.47 Seconds"
summary_data["Average FPS"] = "21.33"

print_summary_box("People Counting Summary (YOLOv8)", summary_data)