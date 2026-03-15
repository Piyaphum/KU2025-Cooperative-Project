import cv2
import torch
import pathlib
from pathlib import Path
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from random import randint
import time
import os
import json
# NEW: เพิ่ม Library ที่จำเป็นสำหรับการสร้างภาพ

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("\n[Warning] Pillow library not found. Cannot create summary image.")
    print("Please install it using: pip install Pillow")
    # หากไม่มี Pillow จะไม่สามารถสร้างภาพสรุปได้ แต่โปรแกรมส่วนอื่นจะยังทำงานต่อ
    pass


# --- Setup ---
pathlib.PosixPath = pathlib.WindowsPath
model = YOLO(r"D:\MEGA\program\yolov8\bestyolov8.pt") # <<<<<<<<<<<<<<< แก้ path โมเดลของคุณที่นี่

# --- DeepSort Tracker Initialization ---
deepsort = DeepSort(
    max_age=10,
    n_init=1,
    max_iou_distance=0.6,
    nms_max_overlap=0.6,
    max_cosine_distance=0.6,
    gating_only_position=True,
    override_track_class=None,
    half=True,
    bgr=True,
    nn_budget=50,
    embedder_gpu=True,
)

# --- Person Class (Simplified for Single Line) ---
class MyPerson:
    def __init__(self, i, xi, yi, max_age):
        self.i = i
        self.x = xi
        self.y = yi
        self.tracks = []
        self.R = randint(0, 255)
        self.G = randint(0, 255)
        self.B = randint(0, 255)
        self.done = False
        self.moving_state = '' # 'up' or 'down'
        self.age = 0
        self.max_age = max_age

    def getId(self):
        return self.i

    def getTracks(self):
        return self.tracks

    def getMstate(self):
        return self.moving_state
        
    def getY(self):
        return self.y

    def updateCoords(self, xn, yn):
        self.age = 0
        self.tracks.append([self.x, self.y])
        self.x = xn
        self.y = yn
        # Determine moving direction based on y-coordinate change
        if len(self.tracks) >= 2:
            if self.tracks[-1][1] < self.tracks[-2][1]:
                self.moving_state = "up"
            elif self.tracks[-1][1] > self.tracks[-2][1]:
                self.moving_state = "down"

    def setDone(self):
        self.done = True

    def timedOut(self):
        self.age += 1
        if self.age > self.max_age:
            self.done = True
        return self.done

class MultiPerson:
    def __init__(self):
        self.persons = []

# --- Main Processing ---
count_in = 0
count_out = 0

input_video_path = r'D:\MEGA\program\test\With Hoodies.mp4'  # <<<<<<<<<<<<<<< แก้ path วิดีโอ input ของคุณที่นี่
output_video_path = r'D:\MEGA\program\output yolo v8 test\counting_yolov8_With Hoodies.mp4'  # <<<<<<<<<<<<<<< แก้ path วิดีโอ output ของคุณที่นี่
cap = cv2.VideoCapture(input_video_path)

if not cap.isOpened():
    print("ไม่สามารถเปิดวิดีโอได้")
    exit()

# --- Video Writer Setup ---
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

# --- Single Counting Line Setup ---
counting_line = height // 2
line_color = (0, 255, 255)
pt1 = [0, counting_line]
pt2 = [width, counting_line]
pts_L1 = np.array([pt1, pt2], np.int32).reshape((-1, 1, 2))

# --- Variables for Tracking & Summary ---
persons_manager = MultiPerson()
max_p_age = 5
already_counted = set()
start_time = time.time()
frame_count = 0
all_confidences = []

print("Processing video, please wait...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # --- Object Detection ---
    results = model.predict(frame, conf=0.3, iou=0.45, verbose=False)
    boxes = results[0].boxes.xyxy.tolist()
    classes = results[0].boxes.cls.tolist()
    names = results[0].names
    confidences = results[0].boxes.conf.tolist()
    
    detections_for_deepsort = []
    for box, cls, conf in zip(boxes, classes, confidences):
        if names[int(cls)] == "head_human":
            all_confidences.append(conf)
            x1, y1, x2, y2 = map(int, box)
            detections_for_deepsort.append([[x1, y1, x2 - x1, y2 - y1], conf, int(cls)])

    # --- Object Tracking ---
    tracks = deepsort.update_tracks(detections_for_deepsort, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue
        
        track_id = track.track_id
        bbox = track.to_tlbr()
        cx, cy = int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2)

        existing_person = None
        for p in persons_manager.persons:
            if p.getId() == track_id:
                existing_person = p
                break

        if existing_person:
            existing_person.updateCoords(cx, cy)
            
            if track_id not in already_counted and len(existing_person.getTracks()) >= 2:
                prev_y = existing_person.getTracks()[-2][1]
                current_y = existing_person.getY()
                direction = existing_person.getMstate()

                if direction == "down" and prev_y < counting_line and current_y >= counting_line:
                    count_in += 1
                    already_counted.add(track_id)
                elif direction == "up" and prev_y > counting_line and current_y <= counting_line:
                    count_out += 1
                    already_counted.add(track_id)
        
        else:
            new_person = MyPerson(track_id, cx, cy, max_p_age)
            persons_manager.persons.append(new_person)

        color = (0, 255, 0)
        cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), color, 2)
        label = f"ID: {track_id}"
        cv2.putText(frame, label, (int(bbox[0]), int(bbox[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    persons_manager.persons = [p for p in persons_manager.persons if not p.timedOut()]

    cv2.polylines(frame, [pts_L1], False, line_color, 2)
    cv2.putText(frame, f'Walk-in: {count_in}', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f'Walk-out: {count_out}', (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    out.write(frame)

# --- Release Resources ---
cap.release()
out.release()
cv2.destroyAllWindows()


# --- Finalization and Summary Printing ---
end_time = time.time()
total_duration = end_time - start_time
average_fps = frame_count / total_duration if total_duration > 0 else 0
avg_confidence = (sum(all_confidences) / len(all_confidences)) * 100 if all_confidences else 0
total_counted = len(already_counted)

# --- Display Summary in Terminal ---
box_width = 60
print("\n" + "=" * box_width)
print("|" + "VIDEO PROCESSING COMPLETE".center(box_width - 2) + "|")
print("|" + "-" * (box_width - 2) + "|")

# Function to format each line
def print_line(key, value, width):
    key_str = f"  {key}"
    value_str = f"{value}  "
    line = f"|{key_str.ljust(20)}: {value_str.rjust(width - 24)}|"
    print(line)

print_line("Output File", os.path.basename(output_video_path), box_width)
print_line("Model", "YOLOv8 + DeepSORT", box_width)
print_line("Total Duration", f"{total_duration:.2f} Seconds", box_width)
print_line("Average FPS", f"{average_fps:.2f}", box_width)
print_line("Avg. Confidence", f"{avg_confidence:.2f}%", box_width)

print("|" + ("-" * (box_width - 2)).rjust(box_width-2) + "|")

print_line("Count (Enter)", count_in, box_width)
print_line("Count (Exit)", count_out, box_width)
print_line("Total Unique IDs", total_counted, box_width)
print("=" * box_width + "\n")


# =================================================================
# === NEW: สร้างไฟล์สรุปผลลัพธ์เป็นรูปภาพ (Image Summary) ===
# =================================================================

def save_summary_as_image(title, data_dict, image_path):
    """
    สร้างและบันทึกข้อมูลสรุปเป็นไฟล์รูปภาพ .png
    """
    try:
        # พยายามโหลดฟอนต์ Consolas ถ้าไม่มีให้ใช้ฟอนต์ดีฟอลต์
        try:
            font_path = "consola.ttf" 
            font = ImageFont.truetype(font_path, 20)
        except (IOError, NameError):
            print(f"Warning: Font '{font_path}' not found. Using default font.")
            font = ImageFont.load_default()

        # คำนวณความกว้างของรูปภาพจากความยาวของข้อความ
        max_label_len = max(len(label) for label in data_dict.keys())
        max_value_len = max(len(str(value)) for value in data_dict.values())
        box_width_chars = max(len(title) + 6, max_label_len + max_value_len + 8)

        # สร้างข้อความแต่ละบรรทัด
        lines = []
        border_line_str = f"═{'═' * (box_width_chars - 2)}═"
        lines.append(f"╔{border_line_str}╗")
        lines.append(f"║ {title.center(box_width_chars - 2)} ║")
        lines.append(f"╠{border_line_str}╣")
        for label, value in data_dict.items():
            formatted_value = str(value).rjust(box_width_chars - max_label_len - 7)
            formatted_line = f"{label.ljust(max_label_len)} : {formatted_value} "
            padding_needed = box_width_chars - len(formatted_line) - 2
            padding = ' ' * padding_needed
            lines.append(f"║ {formatted_line}{padding}║")
        lines.append(f"╚{border_line_str}╝")

        # คำนวณขนาดของรูปภาพ
        char_bbox = font.getbbox('A')
        char_width = char_bbox[2] - char_bbox[0]
        char_height = char_bbox[3] - char_bbox[1] + 5 
        padding = 40
        img_width = int(box_width_chars * char_width) + padding * 2
        img_height = len(lines) * char_height + padding * 2
        
        # สร้างรูปภาพและวาดข้อความ
        image = Image.new("RGB", (img_width, img_height), "black")
        draw = ImageDraw.Draw(image)
        
        y_text = padding
        for line in lines:
            draw.text((padding, y_text), line, font=font, fill="white")
            y_text += char_height
            
        # บันทึกไฟล์
        image.save(image_path)
        print(f"Summary image successfully saved to {image_path}")

    except Exception as e:
        print(f"An error occurred while creating the summary image: {e}")


# --- รวบรวมข้อมูลสำหรับสร้างรูปภาพ ---
summary_data = {
    "Output File": os.path.basename(output_video_path),
    "Model": "YOLOv8 + DeepSORT",
    "Total Duration": f"{total_duration:.2f} Seconds",
    "Average FPS": f"{average_fps:.2f}",
    "Avg. Confidence": f"{avg_confidence:.2f}%",
    "---": "---",
    "Count (Enter)": count_in,
    "Count (Exit)": count_out,
    "Total Unique IDs": total_counted,
}

# --- กำหนด Path และเรียกใช้ฟังก์ชันบันทึกรูปภาพ ---
try:
    summary_image_path = os.path.splitext(output_video_path)[0] + "_summary.png"
    save_summary_as_image("VIDEO PROCESSING COMPLETE", summary_data, summary_image_path)
except NameError:
    # กรณีที่ Pillow ไม่ได้ถูก import สำเร็จ
    print("Could not generate summary image because Pillow library is not available.")
# =================================================================