# 🎥 ระบบนับจำนวนคนจากกล้องวงจรปิด (KU2025 Cooperative Project)

ระบบตรวจจับและนับจำนวนคนเข้า-ออกแบบ Real-time จากวิดีโอกล้องวงจรปิด โดยใช้ Deep Learning ร่วมกับ Object Tracking เปรียบเทียบประสิทธิภาพระหว่าง 3 โมเดลหลัก ได้แก่ **YOLOv5**, **YOLOv8** และ **MobileNetV2 SSD**

---

## 📌 โปรเจคนี้เกี่ยวกับอะไร

โปรเจคนี้เป็นส่วนหนึ่งของโครงการสหกิจศึกษา ปี 2025 มหาวิทยาลัยเกษตรศาสตร์ มีวัตถุประสงค์หลัก คือ:

- **ตรวจจับคน** จากวิดีโอกล้องวงจรปิดมุมสูง (Bird's Eye View)
- **นับจำนวนคนเข้า-ออก** โดยกำหนด Virtual Zone บนภาพ
- **ติดตามตำแหน่งคน** แต่ละคนด้วย ID ที่ไม่ซ้ำกัน
- **เปรียบเทียบผลลัพธ์** ระหว่าง 3 โมเดล ทั้งด้านความแม่นยำและความเร็ว

---

## 🛠️ Tech Stack

| หมวดหมู่ | เทคโนโลยี |
|---|---|
| **ภาษา** | Python 3.x |
| **Computer Vision** | OpenCV (`cv2`) |
| **Object Detection** | YOLOv5, YOLOv8 (Ultralytics), MobileNetV2 SSD (TFLite) |
| **Object Tracking** | SORT, DeepSORT (`deep_sort_realtime`) |
| **Deep Learning** | PyTorch, TensorFlow Lite |
| **Kalman Filter** | FilterPy |
| **Utilities** | NumPy, CVZone, scikit-image |
| **GPU Acceleration** | CUDA 11.0 (NVIDIA) |

---

## ⚙️ หลักการทำงาน

```
วิดีโอกล้องวงจรปิด
       │
       ▼
┌─────────────────┐
│  Object Detection│  ← YOLOv5 / YOLOv8 / MobileNetV2 SSD
│  (ตรวจจับคน)   │
└────────┬────────┘
         │ Bounding Boxes
         ▼
┌─────────────────┐
│ Object Tracking │  ← SORT / DeepSORT + Kalman Filter
│ (กำหนด ID คน)  │
└────────┬────────┘
         │ Tracked ID + Position
         ▼
┌─────────────────┐
│  Zone Detection │  ← ตรวจสอบว่า ID ผ่าน Virtual Zone หรือไม่
│  (นับเข้า-ออก) │
└────────┬────────┘
         │
         ▼
   วิดีโอผลลัพธ์ + จำนวน ENTER/EXIT
```

**ขั้นตอนโดยละเอียด:**

1. **อ่านวิดีโอ** ทีละเฟรมด้วย OpenCV
2. **ตรวจจับ** ตำแหน่งคนในเฟรม → ได้ Bounding Box + ค่า Confidence
3. **กรองผล** ด้วย Background Subtractor (MOG2) เพื่อลด False Positive
4. **ส่ง Detection** เข้า SORT/DeepSORT เพื่อติดตามและกำหนด ID แต่ละคน
5. **ตรวจสอบ Zone**: กำหนด 2 โซน (Area 1, Area 2) บนภาพ
   - ถ้าคนผ่าน Area 1 → Area 2 = **ENTER**
   - ถ้าคนผ่าน Area 2 → Area 1 = **EXIT**
6. **วาดผลลัพธ์** ลงบนเฟรมและบันทึกเป็นวิดีโอ

---

## 📂 โครงสร้างโฟลเดอร์

```
program/
├── mobilenet/          # โมเดล MobileNetV2 SSD (TensorFlow Lite)
│   ├── counting.py           # นับคนแบบพื้นฐาน
│   ├── counting_box.py       # นับพร้อมแสดง Bounding Box + SORT
│   ├── counting_sort.py      # ใช้ SORT Tracker
│   ├── counting_people_box_deepsort.py  # ใช้ DeepSORT Tracker
│   ├── bevmobilenetv22/      # โมเดล TFLite ที่ trained แล้ว
│   └── label_map.pbtxt       # ป้ายกำกับ class
│
├── yolov8/             # โมเดล YOLOv8 (Ultralytics)
│   ├── counting_box.py
│   ├── counting_sort.py
│   ├── counting_track.py
│   ├── counting_people_box_deepsort.py
│   └── bestyolov8.pt         # Weight ที่ดีที่สุดจากการ Train
│
├── yolov5-master/      # โมเดล YOLOv5
│   └── ...
│
├── datasets/           # ชุดข้อมูลสำหรับ Train/Valid/Test
├── diagram/            # แผนภาพสถาปัตยกรรมของแต่ละโมเดล
└── people_log.txt      # Log ผลการนับคน
```

---

## 🚀 การนำไปใช้งาน

### รันระบบด้วย YOLOv8

```python
# แก้ไข path ในไฟล์ yolov8/counting_box.py
input_video_path  = r"path\to\your\video.mp4"
output_video_path = r"path\to\output.mp4"

# รัน
python yolov8/counting_box.py
```

### รันระบบด้วย MobileNetV2 SSD

```python
# แก้ไข path ในไฟล์ mobilenet/counting_box.py หรือเรียกใช้ฟังก์ชัน
tflite_detect_video(
    modelpath  = r"path\to\detect.tflite",
    videopath  = r"path\to\video.mp4",
    lblpath    = r"path\to\label_map.pbtxt",
    outputpath = r"path\to\output.mp4",
    min_conf   = 0.3
)
```

ผลลัพธ์จะเป็นไฟล์วิดีโอที่แสดง:
- **Bounding Box** รอบทุกคนที่ตรวจจับได้
- **ID** ของแต่ละคน
- **ตัวเลข ENTER / EXIT** มุมบนซ้าย

---

## 💻 การติดตั้งเพื่อนำไปใช้ต่อ

### ความต้องการของระบบ

- Python 3.8 หรือสูงกว่า
- NVIDIA GPU (แนะนำ) พร้อม CUDA 11.0
- Windows / Linux

### ขั้นตอนการติดตั้ง

**1. Clone repository**
```bash
git clone https://github.com/Piyaphum/KU2025-Cooperative-Project.git
cd KU2025-Cooperative-Project
```

**2. สร้าง Virtual Environment**
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate
```

**3. ติดตั้ง Dependencies**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics
pip install opencv-python
pip install tensorflow
pip install deep-sort-realtime
pip install filterpy
pip install scikit-image
pip install cvzone
pip install numpy
```

**4. ดาวน์โหลด Model Weights**

- **YOLOv8**: วาง `bestyolov8.pt` ไว้ที่ `yolov8/`
- **MobileNetV2**: วาง `detect.tflite` ไว้ที่ `mobilenet/bevmobilenetv22/saved_model/`

**5. แก้ไข Path วิดีโอ** ในสคริปต์ที่ต้องการรัน แล้วรันได้เลย

---

## 👤 ผู้พัฒนา

- **นายปิยภูมิ มืดคำบง, นางสาวบุญพิทักษ์	ผมเพชร**
— มหาวิทยาลัยเกษตรศาสตร์ — โครงการสหกิจศึกษา 2025
