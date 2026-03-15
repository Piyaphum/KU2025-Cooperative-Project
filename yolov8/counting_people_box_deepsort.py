import cv2
import torch
import pathlib
from pathlib import Path
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import time
import cvzone
import os

# ----------------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------------
pathlib.PosixPath = pathlib.WindowsPath 

model = YOLO(r"D:\MEGA\program\yolov8\bestyolov8.pt") 

CLASS_NAMES = {0: 'person', 1: 'car'} 

VIDEO_PATH = r'D:\MEGA\program\test\Crowd Walking In.mp4' 
OUTPUT_PATH = r'D:\MEGA\program\output yolo v8 test\yolov8_deepsort_Crowd Walking In_v4.mp4' 

# ----------------------------------------------------------------------
# 2. People Counter Class (คัดลอกโครงสร้างจาก detect2.py)
# ----------------------------------------------------------------------
class PeopleCounter:
    def __init__(self):
        self.count_in = 0
        self.count_out = 0
        self.previous_positions = {}
        self.counted_ids = set()
        self.detection_scores = {}
        self.all_global_scores = [] 
        
        # ใช้ค่าเดียวกับ detect2.py เป๊ะ
        self.min_width = 40
        self.min_height = 80
        self.min_area = 3500
        
        # DeepSORT config เหมือน detect2.py
        self.tracker = DeepSort(
            max_age=30,
            n_init=3,
            max_iou_distance=0.7,
            max_cosine_distance=0.2,
            nn_budget=100
        )

    def update_track_accuracy(self, track_id, score):
        if track_id not in self.detection_scores:
            self.detection_scores[track_id] = []
        self.detection_scores[track_id].append(score)
        if len(self.detection_scores[track_id]) > 10:
            self.detection_scores[track_id].pop(0)
    
    def get_track_accuracy(self, track_id):
        if track_id not in self.detection_scores or not self.detection_scores[track_id]:
            return 0
        return sum(self.detection_scores[track_id]) / len(self.detection_scores[track_id])

    def get_overall_avg_accuracy(self):
        if not self.all_global_scores:
            return 0.0
        return sum(self.all_global_scores) / len(self.all_global_scores)

# ----------------------------------------------------------------------
# 3. Print Summary Box
# ----------------------------------------------------------------------
def print_summary_box(title, data_dict):
    max_label_len = max(len(label) for label in data_dict.keys())
    max_value_len = max(len(str(value)) for value in data_dict.values())
    
    box_width = max(len(title) + 6, max_label_len + max_value_len + 8)
    
    border_line = f"═{'═' * (box_width - 2)}═"
    
    print("\n")
    print(f"╔{border_line}╗")
    print(f"║ {title.center(box_width - 2)} ║")
    print(f"╠{border_line}╣")
    
    for label, value in data_dict.items():
        if label == '---':
            print(f"╟{'─' * (box_width - 2)}╢")
            continue
            
        formatted_value = str(value).rjust(box_width - max_label_len - 7)
        formatted_line = f"{label.ljust(max_label_len)} : {formatted_value} "
        padding = ' ' * (box_width - len(formatted_line) - 2)
        print(f"║ {formatted_line}{padding}║")
        
    print(f"╚{border_line}╝")
    print("\n")

# ----------------------------------------------------------------------
# 4. Main Function (เลียนแบบ detect2.py แบบ 1:1)
# ----------------------------------------------------------------------
def yolov8_detect_video(videopath, outputpath, model, class_names, min_conf=0.3):
    counter = PeopleCounter()
    
    cap = None
    out = None
    total_frames = 0
    
    # เปิดวิดีโอ
    cap = cv2.VideoCapture(videopath)
    if not cap.isOpened():
        print(f"Error opening video file: {videopath}")
        return
        
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # เริ่มจับเวลาหลังเปิดวิดีโอสำเร็จ (เหมือน detect2.py)
    start_time = time.time()
    
    # สร้าง video writer
    out = cv2.VideoWriter(outputpath, cv2.VideoWriter_fourcc(*'mp4v'),
                         fps, (frame_width, frame_height))
    
    # กำหนดเส้นนับคน (เหมือน detect2.py)
    counting_line_y = frame_height // 2
    
    # ตัวแปรสำหรับวัด FPS
    prev_time = time.time()
    
    print(f"[INFO] Processing video: {videopath}")
    print(f"[INFO] Resolution: {frame_width}x{frame_height} @ {fps} FPS")
    print(f"[INFO] Counting line Y: {counting_line_y}")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        total_frames += 1

        # ----- YOLO Detection -----
        results = model(frame, stream=True, verbose=False, conf=min_conf)
        
        # แปลงผลการตรวจจับเป็น detections format สำหรับ DeepSORT
        # Format: (bbox, score, class) เหมือน detect2.py
        detections = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
                
            boxes = r.boxes.xyxy.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy()
            scores = r.boxes.conf.cpu().numpy()
            
            for box, cls, score in zip(boxes, classes, scores):
                ymin = int(box[1])
                xmin = int(box[0])
                ymax = int(box[3])
                xmax = int(box[2])
                
                # DeepSORT format: [x, y, w, h]
                bbox = [xmin, ymin, xmax - xmin, ymax - ymin]
                score = float(score)
                cls_int = int(cls)
                
                # กรองเฉพาะ class ที่ต้องการ (person = 0)
                if cls_int == 0:  # person only
                    detections.append((bbox, score, cls_int))
        
        # ----- DeepSORT Update -----
        tracks = counter.tracker.update_tracks(detections, frame=frame)
        
        # วาดเส้นนับคน (เหมือน detect2.py)
        cv2.line(frame, (0, counting_line_y), (frame_width, counting_line_y),
                (0, 255, 0), 2)
        
        # ----- Process Tracks (เลียนแบบ detect2.py) -----
        for track in tracks:
            if not track.is_confirmed():
                continue
                
            bbox = track.to_tlbr()
            track_id = track.track_id
            
            x1, y1, x2, y2 = map(int, bbox)
            width_bbox = x2 - x1
            height_bbox = y2 - y1
            area = width_bbox * height_bbox
            center_y = (y1 + y2) // 2

            # สีกรอบ (เหมือน detect2.py)
            color = (0, 0, 255) if track_id in counter.counted_ids else (0, 255, 0)
            
            # ดึง detection score (เหมือน detect2.py)
            detection_score = None
            if hasattr(track, 'det_conf'):
                detection_score = track.det_conf
            elif hasattr(track, 'last_detection') and len(track.last_detection) > 0:
                detection_score = track.last_detection[1]
            
            # ลองดึงจาก get_det_conf() ด้วย
            if detection_score is None:
                try:
                    detection_score = track.get_det_conf()
                except:
                    pass
                
            if detection_score is not None:
                counter.update_track_accuracy(track_id, detection_score)
            
            # กรองขนาด (เหมือน detect2.py)
            if width_bbox < counter.min_width or height_bbox < counter.min_height or area < counter.min_area:
                continue
            
            # เก็บ global score (เหมือน detect2.py)
            if detection_score is not None:
                counter.all_global_scores.append(detection_score)
                
            # ----- Counting Logic (เลียนแบบ detect2.py แบบ 100%) -----
            if track_id not in counter.counted_ids:
                if track_id in counter.previous_positions:
                    prev_y = counter.previous_positions[track_id]
                    
                    # เช็คการกระโดด (เหมือน detect2.py)
                    if abs(center_y - prev_y) <= frame_height * 0.3:
                        # นับเข้า: จากบนลงล่าง
                        if prev_y < counting_line_y and center_y > counting_line_y:
                            counter.count_in += 1
                            counter.counted_ids.add(track_id)
                        # นับออก: จากล่างขึ้นบน
                        elif prev_y > counting_line_y and center_y < counting_line_y:
                            counter.count_out += 1
                            counter.counted_ids.add(track_id)
            
            # อัพเดทตำแหน่ง
            counter.previous_positions[track_id] = center_y

            # แสดง accuracy (เหมือน detect2.py)
            accuracy = counter.get_track_accuracy(track_id) * 100
            if accuracy > 0:
                label = f"ID: {track_id} ({accuracy:.1f}%)"
            else:
                label = f"ID: {track_id}"
            
            # วาดกรอบและข้อความ (เหมือน detect2.py)
            cvzone.putTextRect(frame, label, (x1, y1-10), scale=1, thickness=2, colorR=color)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
        # ----- แสดงผล (เลียนแบบ detect2.py) -----
        curr_time = time.time()
        processing_time = curr_time - prev_time
        fps_display = 1.0 / processing_time if processing_time > 0 else 0
        prev_time = curr_time
        
        overall_accuracy_display = counter.get_overall_avg_accuracy()
        
        # แสดง IN/OUT (เหมือน detect2.py)
        cvzone.putTextRect(frame, f"IN: {counter.count_in}", (10, 30), scale=2)
        cvzone.putTextRect(frame, f"OUT: {counter.count_out}", (10, 80), scale=2)
        
        # แสดงข้อมูล Model (เหมือน detect2.py)
        cvzone.putTextRect(frame, f'YOLOv8/DeepSORT', (frame_width - 300, 30), 1.5, 2, colorR=(255, 100, 0))
        cvzone.putTextRect(frame, f'FPS: {fps_display:.2f}', (frame_width - 300, 80), 1.5, 2)
        cvzone.putTextRect(frame, f'Avg. Conf: {overall_accuracy_display:.2f}', (frame_width - 300, 130), 1.5, 2)

        out.write(frame)
        
    # ----- Cleanup (เหมือน detect2.py) -----
    end_time = time.time()
    
    if cap:
        cap.release()
    if out:
        out.release()
    
    # ----- สรุปผล (เหมือน detect2.py) -----
    total_duration = end_time - start_time
    average_fps = total_frames / total_duration if total_duration > 0 else 0
    overall_accuracy = counter.get_overall_avg_accuracy() * 100
    total = counter.count_in + counter.count_out
    
    summary_data = {
        "Output File": os.path.basename(outputpath),
        "Model": "YOLOv8 + DeepSORT",
        "Total Duration": f"{total_duration:.2f} Seconds",
        "Total Frames": total_frames,
        "Average FPS": f"{average_fps:.2f}",
        "Avg. Confidence": f"{overall_accuracy:.2f}%",
        "---": "---",
        "Count (Enter)": counter.count_in,
        "Count (Exit)": counter.count_out,
        "Total ID Tracked": total
    }
    
    print_summary_box("People Counting Summary (YOLOv8/DeepSORT)", summary_data)


if __name__ == "__main__":
    yolov8_detect_video(
        videopath=VIDEO_PATH,
        outputpath=OUTPUT_PATH,
        model=model,
        class_names=CLASS_NAMES,
        min_conf=0.3  # ใช้ค่าเดียวกับ detect2.py
    )