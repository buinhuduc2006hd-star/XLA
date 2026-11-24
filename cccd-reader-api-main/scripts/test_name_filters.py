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
if crop is None:
    print("Cannot read crop_name_exact.jpg")
    sys.exit(1)

H, W = crop.shape[:2]
gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

tests = {}

# 1. CLAHE với các clipLimit khác nhau
for clip in [1.0, 1.5, 2.0, 3.0]:
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(4, 4))
    tests[f"CLAHE_gray_{clip}"] = clahe.apply(gray)

# 2. Resize + CLAHE
for scale in [1.5, 2.0]:
    resized = cv2.resize(gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
    tests[f"Resize_{scale}_CLAHE"] = clahe.apply(resized)

# 3. Gamma correction (làm rõ dấu)
for gamma in [0.7, 0.8, 1.2, 1.5]:
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    tests[f"Gamma_{gamma}"] = cv2.LUT(gray, table)

# 4. Bilateral filter + CLAHE
bilateral = cv2.bilateralFilter(gray, 5, 50, 50)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
tests["Bilateral_CLAHE"] = clahe.apply(bilateral)

# 5. Dilation nhẹ để làm đậm dấu nặng
kernel = np.ones((2, 2), np.uint8)
erode = cv2.erode(gray, kernel, iterations=1) # chữ đen trên nền sáng -> erode làm chữ đậm hơn
tests["Erode_bold"] = erode

for name, img in tests.items():
    res = reader.readtext(img, detail=0)
    print(f"{name:20s} -> {res}")
