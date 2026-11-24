import sys
from pathlib import Path
API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

import cv2
import easyocr
import numpy as np
from services.calibrated_rois import RECTIFIED_BOX_GPLX_FULL_NAME, _crop_region
from services.pipeline_pose import get_document_pose_detector, get_document_rectifier

img_path = API_DIR / "datasets" / "document_pose" / "images" / "test" / "gplx_1794202636401_499751437511627297_2033087232165695992_05b594d5fe7d894f557b72d1eda3619c_jpg.rf.97d268ccb853685a4cdaf45a9c01e4b4.jpg"
img = cv2.imread(str(img_path))
detector = get_document_pose_detector()
rectifier = get_document_rectifier()

pose_res = detector.detect(img, expected_type="gplx")
rect_res = rectifier.rectify_from_corners(img, pose_res.corners)
rectified = rect_res.rectified_image

crop = _crop_region(rectified, "full_name", RECTIFIED_BOX_GPLX_FULL_NAME)
reader = easyocr.Reader(["vi", "en"], gpu=False)

print("--- THỬ NGHIỆM TIỀN XỬ LÝ VÙNG HỌ VÀ TÊN ---")

# 1. Raw crop (BGR)
print("1. Raw BGR:", reader.readtext(crop, detail=0))

# 2. Raw Gray
gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
print("2. Raw Gray:", reader.readtext(gray, detail=0))

# 3. Upscale 1.5x Raw BGR
h, w = crop.shape[:2]
crop_15x = cv2.resize(crop, (int(w * 1.5), int(h * 1.5)), interpolation=cv2.INTER_CUBIC)
print("3. Upscale 1.5x BGR:", reader.readtext(crop_15x, detail=0))

# 4. Upscale 2.0x Raw BGR
crop_2x = cv2.resize(crop, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
print("4. Upscale 2.0x BGR:", reader.readtext(crop_2x, detail=0))

# 5. Upscale 2.0x + Light CLAHE
gray_2x = cv2.cvtColor(crop_2x, cv2.COLOR_BGR2GRAY)
clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
gray_clahe = clahe.apply(gray_2x)
print("5. Upscale 2.0x + Light CLAHE:", reader.readtext(gray_clahe, detail=0))

# 6. Erode (current _preprocess_gplx_name)
kernel = np.ones((2, 2), np.uint8)
eroded = cv2.erode(gray, kernel, iterations=1)
clahe2 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
print("6. Current Erode + CLAHE 2.0:", reader.readtext(clahe2.apply(eroded), detail=0))
