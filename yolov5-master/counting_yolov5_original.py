import cv2
import torch
from utils.general import non_max_suppression , scale_boxes
import torchvision.transforms as transforms
import pathlib
from pathlib import Path
import numpy as np
from deep_sort_pytorch.utils.parser import get_config
from deep_sort_pytorch.deep_sort import DeepSort
import warnings
warnings.simplefilter("ignore", category=FutureWarning)
pathlib.PosixPath = pathlib.WindowsPath
from models.common import DetectMultiBackend
from utils.torch_utils import select_device
from utils.dataloaders import IMG_FORMATS, VID_FORMATS, LoadImages, LoadScreenshots, LoadStreams
from utils.general import (
    LOGGER,
    Profile,
    check_file,
    check_img_size,
    check_imshow,
    check_requirements,
    colorstr,
    cv2,
    increment_path,
    non_max_suppression,
    print_args,
    scale_boxes,
    strip_optimizer,
    xyxy2xywh,
)
from random import randint
import time
import os

# --- NEW: เพิ่มการ import สำหรับสร้างรูปภาพ ---
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("Pillow library not found. Please install it using: pip install Pillow")
    exit()

# =================================================================
# === ฟังก์ชันแสดงผลและบันทึก Summary ===
# =================================================================
def print_summary_box(title, data_dict):
    """
    จัดรูปแบบการแสดงผลลัพธ์ใน Terminal ให้อยู่ในกรอบสี่เหลี่ยม
    """
    max_label_len = max(len(label) for label in data_dict.keys())
    max_value_len = max(len(str(value)) for value in data_dict.values())
    box_width = max(len(title) + 6, max_label_len + max_value_len + 8)
    border_line = f"═{'═' * (box_width - 2)}═"
    print("\n")
    print(f"╔{border_line}╗")
    print(f"║ {title.center(box_width - 2)} ║")
    print(f"╠{border_line}╣")
    for label, value in data_dict.items():
        formatted_value = str(value).rjust(box_width - max_label_len - 7)
        formatted_line = f"{label.ljust(max_label_len)} : {formatted_value} "
        padding = ' ' * (box_width - len(formatted_line) - 2)
        print(f"║ {formatted_line}{padding}║")
    print(f"╚{border_line}╝")
    print("\n")

def save_summary_as_image(title, data_dict, image_path):
    """
    สร้างและบันทึกข้อมูลสรุปเป็นไฟล์รูปภาพ .png
    """
    try:
        try:
            font_path = "consola.ttf"
            font = ImageFont.truetype(font_path, 20)
        except IOError:
            print(f"Warning: Font '{font_path}' not found. Using default font.")
            font = ImageFont.load_default()

        max_label_len = max(len(label) for label in data_dict.keys())
        max_value_len = max(len(str(value)) for value in data_dict.values())
        box_width_chars = max(len(title) + 6, max_label_len + max_value_len + 8)

        lines = []
        border_line_str = f"═{'═' * (box_width_chars - 2)}═"
        lines.append(f"╔{border_line_str}╗")
        lines.append(f"║ {title.center(box_width_chars - 2)} ║")
        lines.append(f"╠{border_line_str}╣")
        for label, value in data_dict.items():
            formatted_value = str(value).rjust(box_width_chars - max_label_len - 7)
            formatted_line = f"{label.ljust(max_label_len)} : {formatted_value} "
            padding = ' ' * (box_width_chars - len(formatted_line) - 2)
            lines.append(f"║ {formatted_line}{padding}║")
        lines.append(f"╚{border_line_str}╝")

        char_bbox = font.getbbox('A')
        char_width = char_bbox[2] - char_bbox[0]
        char_height = char_bbox[3] - char_bbox[1] + 5
        padding = 40
        img_width = int(box_width_chars * char_width) + padding * 2
        img_height = len(lines) * char_height + padding * 2
        
        image = Image.new("RGB", (img_width, img_height), "black")
        draw = ImageDraw.Draw(image)
        
        y_text = padding
        for line in lines:
            draw.text((padding, y_text), line, font=font, fill="white")
            y_text += char_height
            
        image.save(image_path)
        print(f"Summary image saved to {image_path}")

    except Exception as e:
        print(f"An error occurred while creating the summary image: {e}")
# =================================================================

device = select_device("cpu")
model = DetectMultiBackend(r"D:\MEGA\program\yolov5-master\best4.pt", device=device, dnn=False, fp16=False)
stride, names, pt = model.stride, model.names, model.pt
imgsz = check_img_size((640,640),s=stride)

object_tracker = {}
counted_ids = set()
person_state = {}

class MyPerson:
    tracks = []
    def __init__(self, i, xi, yi , wi , hi , max_age):
        self.i = i
        self.x = xi
        self.y = yi
        self.tracks = []
        self.R = randint(0,255)
        self.G = randint(0,255)
        self.B = randint(0,255)
        self.done = False
        self.state = '0'
        self.state_walk = '0'
        self.moving_state = ''
        self.going = ''
        self.state_going = False
        self.age = 0
        self.max_age = max_age
        self.dir = None
        self.h = hi
        self.w = wi
    def getRGB(self):
        return (self.R,self.G,self.B)
    def getTracks(self):
        return self.tracks
    def getId(self):
        return self.i
    def getState(self):
        return self.state
    def getDir(self):
        return self.dir
    def getX(self):
        return self.x
    def getY(self):
        return self.y
    def getH(self):
        return self.h
    def getW(self):
        return self.w
    def getDone(self):
        return self.done
    def getMstate(self):
        return self.moving_state
    def getGstate(self):
        return self.state_going
    def getGoing(self):
        return self.going
    def set_GoingUp(self):
        self.going = "up"
    def set_GoingDown(self):
        self.going = "down"
    def setState(self):
        self.state_going = True
    def updateCoords(self, xn, yn , wn , hn):
        self.age = 0
        self.tracks.append([self.x,self.y])
        self.x = xn
        self.y = yn
        self.h = hn
        self.w = wn
        if len(self.tracks) >= 2:
            if self.tracks[-1][1] < self.tracks[-2][1]:
                self.moving_state = "up"
            elif self.tracks[-1][1] > self.tracks[-2][1]:
                self.moving_state = "down"
    def setDone(self):
        self.done = True
    def timedOut(self):
        return self.done
    def going_UP(self,mid_start,mid_end):
        if len(self.tracks) >= 2:
            if self.state == '0':
                if self.tracks[-1][1] < mid_end and self.tracks[-2][1] >= mid_end and self.going =="up":
                    state = '1'
                    self.dir = 'up'
                    return True
            else:
                return False
        else:
            return False
    def going_DOWN(self,mid_start,mid_end):
        if len(self.tracks) >= 2:
            if self.state == '0':
                if self.tracks[-1][1] > mid_start and self.tracks[-2][1] <= mid_start and self.going=="down":
                    state = '1'
                    self.dir = 'down'
                    return True
            else:
                return False
        else:
            return False
    def age_one(self):
        self.age += 1
        if self.age > self.max_age:
            self.done = True
        return True
    def reversed_direction(self, mid_start, mid_end):
        if len(self.tracks) >= 2:
            if self.dir == 'up' and self.tracks[-1][1] > mid_start and self.tracks[-2][1] <= mid_start:
                self.dir = 'down'
                return 'down'
            elif self.dir == 'down' and self.tracks[-1][1] < mid_end and self.tracks[-2][1] >= mid_end:
                self.dir = 'up'
                return 'up'
        return None

class MultiPerson:
    def __init__(self, persons, xi, yi):
        self.persons = persons
        self.x = xi
        self.y = yi
        self.tracks = []
        self.R = randint(0,255)
        self.G = randint(0,255)
        self.B = randint(0,255)
        self.done = False

def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, stride=32):
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)
    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scaleFill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, ratio, (dw, dh)

count_in = 0
count_out = 0

input_video_path = r'D:\MEGA\program\test\With Hoodies.mp4'
output_video_path = r'D:\MEGA\program\output yolo v5 test\original\counting_yolov5_original_With Hoodies.mp4'
cap = cv2.VideoCapture(input_video_path)

if not cap.isOpened():
    print("ไม่สามารถเปิดวิดีโอได้")
    exit()

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

frameArea = height*width
areaTH = frameArea/250
line_up = int((2*(height/5)) - 200)
line_down = int((3*(height/5)) + 200)
up_limit = int((height/2))
down_limit = int((height/2))

line_down_color = (255,0,0)
line_up_color = (0,0,255)
pt1 = [0,line_down]
pt2 = [width,line_down]
pts_L1 = np.array([pt1,pt2], np.int32).reshape((-1,1,2))
pt3 = [0,line_up]
pt4 = [width,line_up]
pts_L2 = np.array([pt3,pt4],np.int32).reshape((-1,1,2))
pt5 = [0, up_limit]
pt6 = [width, up_limit]
pts_L3 = np.array([pt5,pt6], np.int32).reshape((-1,1,2))
pt7 = [0, down_limit]
pt8 = [width, down_limit]
pts_L4 = np.array([pt7,pt8], np.int32).reshape((-1,1,2))

font = cv2.FONT_HERSHEY_SIMPLEX
persons = []
max_p_age = 5
already_counted = set()
detections = []
multi_person = MultiPerson(persons,0,0)

deepsort = DeepSort(
    r"D:\MEGA\program\yolov5-master\deep_sort_pytorch\deep_sort\deep\checkpoint\original_ckpt.t7",
    max_dist=0.6,
    min_confidence=0.5,
    nms_max_overlap=0.6,
    max_iou_distance=0.6,
    max_age=10,
    n_init=1,
    nn_budget=50,
    use_cuda=True
)

# --- NEW: ตัวแปรสำหรับ Summary ---
start_time = time.time()
total_frames = 0
all_confidence_scores = []

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    total_frames += 1  # --- NEW ---
    frame_0 = frame.copy()
    frame = letterbox(frame,(640,640), stride=stride, auto=True)[0]
    frame = frame.transpose((2, 0, 1))[::-1]
    frame = np.ascontiguousarray(frame)
    frame = torch.from_numpy(frame).to(device="cpu")
    frame = frame.half() if model.fp16 else frame.float()
    frame /= 255.0
    if len(frame.shape) == 3:
        frame = frame[None]
    
    if model.xml and frame.shape[0] > 1:
        frame_1 = torch.chunk(frame, frame.shape[0], 0)
    
    if model.xml and frame.shape[0] > 1:
        pred = None
        for f in frame_1:
            if pred is None:
                pred = model(f).unsqueeze(0)
            else:
                pred = torch.cat((pred, model(f, augment=False, visualize=False).unsqueeze(0)), dim=0)
        pred = [pred, None]
    else:
        pred = model(frame, augment=False, visualize=False)
    
    detections = non_max_suppression(pred, 0.3, 0.45)
    
    det = []
    xywhs = []
    confs = []
    clss = []
    
    for i, detection in enumerate(detections):
        if len(detection):
            detection[:, :4] = scale_boxes(frame.shape[2:], detection[:, :4], frame_0.shape).round()
            
            xywhs = xyxy2xywh(detection[:, 0:4])
            confs = detection[:, 4]
            clss = detection[:, 5]
            
            all_confidence_scores.extend(confs.cpu().tolist())  # --- NEW ---
            
            xywhs = torch.Tensor(xywhs)
            confs = torch.Tensor(confs)
            
            tracks = deepsort.update(xywhs.cpu(), confs.cpu(), clss, frame_0)
            
            if len(tracks[0]) > 0:
                for track in list(tracks[0]):
                    # แปลงเป็น numpy array ถ้าเป็น tensor
                    if torch.is_tensor(track):
                        track = track.cpu().numpy()
                    
                    # แปลงเป็น flat array
                    track = np.asarray(track).flatten()
                    
                    if len(track) < 5:
                        continue
                    
                    bbox = track[0:4]
                    cls = int(track[4])
                    track_id = int(track[5])
                    
                    x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    
                    state = ""
                    going = ""
                    new = True
                    
                    for p in multi_person.persons:
                        if p.getId() == track_id:
                            state = p.getDir()
                            going = p.getGoing()
                            if abs(int(x)) <= width and abs(int(y)) <= height:
                                new = False
                                p.updateCoords(int(x), int(y), int(w), int(h))
                                
                                label = f"ID: {track_id} :{state} , {going}"
                                labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                                label_ymin = max(int(y), labelSize[1] + 10)
                                cv2.rectangle(frame_0, (int(x), label_ymin - labelSize[1] - 10),
                                            (int(x) + labelSize[0], label_ymin + baseLine - 10),
                                            (255, 255, 255), cv2.FILLED)
                                text_position = (int(x), label_ymin - 7)
                                color = (0, 255, 0)
                                cv2.putText(frame_0, label, text_position, cv2.FONT_HERSHEY_SIMPLEX,
                                          0.5, color, 1, cv2.LINE_AA)
                                
                                if p.getGstate() == False:
                                    p.setState()
                                    temp = p.getTracks()
                                    if temp and temp[0][1] <= down_limit:
                                        p.set_GoingDown()
                                    elif temp and temp[0][1] >= up_limit:
                                        p.set_GoingUp()
                                
                                if track_id not in already_counted:
                                    if p.going_UP(line_down, line_up):
                                        already_counted.add(track_id)
                                        count_out += 1
                                        print(f"ID: {track_id} crossed going up at {time.strftime('%c')} : count out [{count_out}]")
                                    elif p.going_DOWN(line_down, line_up):
                                        already_counted.add(track_id)
                                        count_in += 1
                                        print(f"ID: {track_id} crossed going down at {time.strftime('%c')} : count in [{count_in}]")
                                
                                reversed_dir = p.reversed_direction(line_down, line_up)
                                if reversed_dir == 'up' and track_id in already_counted:
                                    count_out += 1
                                    count_in -= 1 if count_in > 0 else 0
                                    print(f"ID: {track_id} reversed direction to up at {time.strftime('%c')} : count out [{count_out}]")
                                elif reversed_dir == 'down' and track_id in already_counted:
                                    count_in += 1
                                    count_out -= 1 if count_out > 0 else 0
                                    print(f"ID: {track_id} reversed direction to down at {time.strftime('%c')} : count in [{count_in}]")
                                
                                if p.getDir() == 'down' and p.getY() > down_limit:
                                    p.setDone()
                                elif p.getDir() == 'up' and p.getY() < up_limit:
                                    p.setDone()
                    
                    if new:
                        new_tracker = MyPerson(track_id, int(x), int(y), int(w), int(h), max_p_age)
                        multi_person.persons.append(new_tracker)
                    
                    color = (0, 255, 0)
                    cv2.rectangle(frame_0, (int(x), int(y)), (int(w), int(h)), color, 2)
    
    cv2.polylines(frame_0, [pts_L1], False, line_down_color, 2)
    cv2.polylines(frame_0, [pts_L2], False, line_up_color, 2)
    cv2.polylines(frame_0, [pts_L3], False, (0, 0, 0), 2)
    cv2.polylines(frame_0, [pts_L4], False, (0, 0, 0), 2)
    cv2.putText(frame_0, f'Walk-in: {count_in}', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame_0, f'Walk-out: {count_out}', (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame_0, f'Diff : {abs(count_in - count_out)}', (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    
    out.write(frame_0)

cap.release()
out.release()
print("Detection completed.")

# --- NEW: ส่วนสรุปผล ---
end_time = time.time()
total_duration = end_time - start_time
avg_fps = total_frames / total_duration if total_duration > 0 else 0
avg_confidence = (sum(all_confidence_scores) / len(all_confidence_scores)) * 100 if all_confidence_scores else 0.0

summary_data = {
    "Output File": os.path.basename(output_video_path),
    "Model": "YOLOv5 + DeepSort",
    "Total Duration": f"{total_duration:.2f} Seconds",
    "Average FPS": f"{avg_fps:.2f}",
    "Avg. Confidence": f"{avg_confidence:.2f}%",
    "---": "---",
    "Count (Enter)": count_in,
    "Count (Exit)": count_out,
    "Total ID Tracked": len(already_counted)
}

# 1. แสดงผลใน Terminal
print_summary_box("People Counting Summary", summary_data)

# 2. บันทึกสรุปเป็นไฟล์รูปภาพ
summary_image_path = os.path.splitext(output_video_path)[0] + "_summary.png"
save_summary_as_image("People Counting Summary", summary_data, summary_image_path)
# --- END NEW ---