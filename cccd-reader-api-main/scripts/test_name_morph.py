import sys
from pathlib import Path
import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.document_orientation import get_shared_easyocr_reader

reader = get_shared_easyocr_reader()

crop = cv2.imread("cccd-reader-api-main/debug_output/crop_name_exact.jpg")
gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

tests = {}

# Thử Erode (chữ đậm) kết hợp CLAHE
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
cl = clahe.apply(gray)
kernel1 = np.ones((2, 2), np.uint8)
tests["cl_then_erode"] = cv2.erode(cl, kernel1, iterations=1)
tests["erode_then_cl"] = clahe.apply(cv2.erode(gray, kernel1, iterations=1))

# Thử Dilation (làm mỏng nét một chút để tách dấu nặng khỏi chữ O)
tests["dilate_1"] = cv2.dilate(gray, kernel1, iterations=1)
tests["cl_then_dilate"] = cv2.dilate(cl, kernel1, iterations=1)

# Thử unsharp mask trên Erode
unsharp = cv2.addWeighted(cv2.erode(gray, kernel1, iterations=1), 1.5, cv2.GaussianBlur(gray, (0, 0), 1.5), -0.5, 0)
tests["unsharp_erode"] = unsharp

# Thử với morphology opening / closing
kernel_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
tests["morph_open"] = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_cross)
tests["morph_close"] = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel_cross)

for name, img in tests.items():
    res = reader.readtext(img, detail=0)
    print(f"{name:20s} -> {res}")
