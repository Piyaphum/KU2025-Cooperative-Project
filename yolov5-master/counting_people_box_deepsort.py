import cv2
import torch
import pathlib
import numpy as np
# NOTE: ใช้ deep_sort_realtime จากไลบรารีภายนอก
from deep_sort_realtime.deepsort_tracker import DeepSort 
import cvzone
import time
import warnings

# ตั้งค่าให้ pathlib ใช้งานบน Windows ได้
pathlib.PosixPath = pathlib.WindowsPath

# ปิด Warning ที่ไม่จำเป็น
warnings.simplefilter("ignore", category=FutureWarning)

# นำเข้าเฉพาะสิ่งจำเป็น
try:
    from utils.general import non_max_suppression, scale_boxes, check_img_size
    from utils.augmentations import letterbox 
except ImportError:
    # สำหรับผู้ที่ไม่ได้อยู่ในสภาพแวดล้อม YOLOv5 ที่สมบูรณ์
    pass

# =========================================================================
# 1. คลาส PeopleCounter (สำหรับจัดการการนับ)
# =========================================================================

class PeopleCounter:
    def __init__(self, frame_height):
        self.count_in = 0
        self.count_out = 0
        self.previous_positions = {}
        self.counted_ids = set()
        self.all_global_scores = []
        
        self.min_width = 40
        self.min_height = 50 
        self.min_area = 2000 
        self.counting_line_y = frame_height // 2

    def update_tracking_info(self, track_id, center_y, detection_score, height):
        if detection_score is not None:
            self.all_global_scores.append(detection_score)
            
        if track_id not in self.counted_ids:
            if track_id in self.previous_positions:
                prev_y = self.previous_positions[track_id]
                
                if abs(center_y - prev_y) <= height * 0.3:
                    if prev_y < self.counting_line_y and center_y > self.counting_line_y:
                        self.count_in += 1
                        self.counted_ids.add(track_id)
                    elif prev_y > self.counting_line_y and center_y < self.counting_line_y:
                        self.count_out += 1
                        self.counted_ids.add(track_id)
        
        self.previous_positions[track_id] = center_y

    def get_overall_avg_accuracy(self):
        if not self.all_global_scores:
            return 0.0
        return np.mean(self.all_global_scores)
    
    def get_total_id_tracked(self):
        return len(self.previous_positions)

# =========================================================================
# 2. ตั้งค่าเริ่มต้นและการโหลดโมเดล (Configuration & Model Loading)
# =========================================================================

REPO_PATH = r'D:\MEGA\program\yolov5-master'
WEIGHTS_PATH = r'D:\MEGA\program\yolov5-master\v5best2.pt'
DEFAULT_VIDEO_PATH = r'D:\MEGA\program\test\With Hoodies.mp4'
OUTPUT_VIDEO_PATH = r'D:\MEGA\program\output yolo v5 test\yolov5_deepsort_With Hoodies.mp4'
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'

deepsort = DeepSort(
    max_age=30, n_init=3, max_iou_distance=0.7, 
    max_cosine_distance=0.5, nn_budget=50, embedder_gpu=True,
)

try:
    model = torch.hub.load(
        repo_or_dir=REPO_PATH, 
        model='custom', 
        path=WEIGHTS_PATH, 
        source='local', 
        device=DEVICE
    )
    model.conf = 0.40 
    model.iou = 0.45
    stride = int(model.stride)
    names = model.names
    imgsz = check_img_size((640,640),s=stride)
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# =========================================================================
# 3. ลูปหลักประมวลผล (Main Processing Loop)
# ************** ลบการแสดงผล Real-Time และ cv2.imshow ออก **************
# =========================================================================

is_webcam = False
source_input = DEFAULT_VIDEO_PATH
cap = cv2.VideoCapture(source_input)

if not cap.isOpened():
    print(f"❌ ERROR: ไม่สามารถเปิดแหล่งที่มา: {source_input} ได้")
    exit()
        
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
FPS = cap.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, int(FPS), (W, H))

people_counter = PeopleCounter(H)
frame_processed_count = 0     
total_start_time = time.time()

print(f"--- ▶️ กำลังประมวลผลวิดีโอไฟล์: {DEFAULT_VIDEO_PATH} (กรุณารอ...) ---")

while cap.isOpened():
    ret, frame_0 = cap.read() 
    
    if not ret:
        break
    
    frame_processed_count += 1
    
    # YOLOv5 Inference & NMS
    frame, ratio, pad = letterbox(frame_0, imgsz, stride=stride, auto=True)
    frame = frame.transpose((2, 0, 1))[::-1]  
    frame = np.ascontiguousarray(frame)  
    frame = torch.from_numpy(frame).to(DEVICE)
    frame = frame.half() if next(model.parameters()).dtype == torch.float16 else frame.float()
    frame /= 255.0 
    if len(frame.shape) == 3:
        frame = frame[None] 

    with torch.no_grad():
        pred = model(frame, augment=False)[0] 
        
    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
    
    if pred.ndim == 3 and pred.shape[1] < pred.shape[2]:
        pred = pred.transpose(1, 2)

    if pred.ndim < 3 or pred.shape[1] == 0:
        det = []
    else:
        pred = non_max_suppression(pred, model.conf, model.iou)
        det = pred[0]

    dets_for_deepsort = []
    if len(det):
        det[:, :4] = scale_boxes(frame.shape[2:], det[:, :4], frame_0.shape).round()
        
        for *xyxy, conf, cls in det:
            x1, y1, x2, y2 = [int(x) for x in xyxy]
            w = x2 - x1
            h = y2 - y1
            class_name = names[int(cls.item())]
            
            dets_for_deepsort.append(([x1, y1, w, h], conf.item(), class_name))
            
    # DeepSORT Update
    tracked_objects = deepsort.update_tracks(dets_for_deepsort, frame=frame_0)

    # Counting & Drawing (for output video)
    line_y = people_counter.counting_line_y
    cv2.line(frame_0, (0, line_y), (W, line_y), (0, 255, 0), 2)
    
    for track in tracked_objects:
        if not track.is_confirmed():
            continue
            
        bbox_tlbr = track.to_tlbr()
        track_id = track.track_id
            
        x1, y1, x2, y2 = map(int, bbox_tlbr)
        width_bbox = x2 - x1
        height_bbox = y2 - y1
        area = width_bbox * height_bbox
        center_y = (y1 + y2) // 2

        if (width_bbox < people_counter.min_width or 
            height_bbox < people_counter.min_height or 
            area < people_counter.min_area):
            continue
        
        detection_score = track.det_conf
        people_counter.update_tracking_info(track_id, center_y, detection_score, H)

        color = (0, 255, 0)
        label = f"ID: {track_id}"
        cv2.rectangle(frame_0, (x1, y1), (x2, y2), color, 2)
        cvzone.putTextRect(frame_0, label, (x1, y1-10), scale=1, thickness=2, colorR=color, offset=5)
        
    out.write(frame_0)

# =========================================================================
# 4. สรุปผลสุดท้าย (Final Summary Output - ปรับการจัดเรียงกรอบ)
# =========================================================================

if cap is not None:
    cap.release()
if out is not None:
    out.release()
    
total_end_time = time.time()
total_time_taken = total_end_time - total_start_time

# คำนวณค่าสุดท้าย
final_avg_fps = frame_processed_count / total_time_taken if total_time_taken > 0 else 0.0
final_overall_accuracy = people_counter.get_overall_avg_accuracy() * 100
total_id_tracked = people_counter.get_total_id_tracked()
model_name = "YOLOv5 + DeepSORT" 
output_file_display = OUTPUT_VIDEO_PATH # ใช้ path เต็ม

# กำหนดความกว้างรวมของกรอบ (อิงจากภาพประมาณ 60)
WIDTH = 60
LINE_CHAR = "═"
BORDER_CHAR = "║"
MID_SEPARATOR = ":"
ENTRY_WIDTH = 19 # ความกว้างของป้าย (เช่น 'Output File')

# --- สร้าง Header ---
header_text = f"People Counting Summary (YOLOv5)"
print("\n" + BORDER_CHAR + LINE_CHAR * (WIDTH - 2) + BORDER_CHAR)
print(f"║{header_text:^{WIDTH-2}}║")
print("╠" + "═" * (WIDTH - 2) + "╣")

# --- ส่วนข้อมูลหลัก ---
# ความกว้างที่เหลือสำหรับค่า = WIDTH - 2 (กรอบ) - 1 (ช่องว่าง) - 1 (:) - 1 (ช่องว่าง) - ENTRY_WIDTH
VALUE_WIDTH = WIDTH - 2 - 2 - ENTRY_WIDTH 
format_value = lambda x: f"{x:<{VALUE_WIDTH}}"

print(f"║ {'Output File':<{ENTRY_WIDTH}}{MID_SEPARATOR} {format_value(output_file_display)}║")
print(f"║ {'Model':<{ENTRY_WIDTH}}{MID_SEPARATOR} {format_value(model_name)}║")
print(f"║ {'Total Duration':<{ENTRY_WIDTH}}{MID_SEPARATOR} {format_value(f'{total_time_taken:.2f} Seconds')}║")
print(f"║ {'Average FPS':<{ENTRY_WIDTH}}{MID_SEPARATOR} {format_value(f'{final_avg_fps:.2f}')}║")
print(f"║ {'Avg. Confidence':<{ENTRY_WIDTH}}{MID_SEPARATOR} {format_value(f'{final_overall_accuracy:.2f}%')}║")

# --- สร้างเส้นแบ่งกลาง ---
print("╟" + "─" * ENTRY_WIDTH + "─" + MID_SEPARATOR + "─" + "─" * (VALUE_WIDTH-1) + "╢")

# --- ส่วนการนับ ---
print(f"║ {'Count (Enter)':<{ENTRY_WIDTH}}{MID_SEPARATOR} {format_value(people_counter.count_in)}║")
print(f"║ {'Count (Exit)':<{ENTRY_WIDTH}}{MID_SEPARATOR} {format_value(people_counter.count_out)}║")
print(f"║ {'Total ID Tracked':<{ENTRY_WIDTH}}{MID_SEPARATOR} {format_value(total_id_tracked)}║")

# --- สร้าง Footer ---
print("╚" + "═" * (WIDTH - 2) + "╝")