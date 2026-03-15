# import torch; print(torch.__version__)
# import Path
# from pathlib import Path
import pathlib
pathlib.PosixPath = pathlib.WindowsPath
import torch
from models.common import DetectMultiBackend

# โหลดโมเดล (ใช้เวอร์ชันที่เทรนแล้ว หรือ pre-trained)
model_path = "best4.pt"  # หรือ path ไปยัง best.pt ของคุณ
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# โหลดโมเดล
model = DetectMultiBackend(model_path, device=device)
model.model.eval()  # ตั้งค่าเป็น evaluation mode

# แสดง Model Summary
print(model.model)
