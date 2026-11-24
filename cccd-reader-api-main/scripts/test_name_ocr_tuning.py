import sys
from pathlib import Path
import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.calibrated_rois import _normalize_width
from services.document_orientation import get_shared_easyocr_reader

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()
reader = get_shared_easyocr_reader()

img_p = Path("cccd-reader-api-main/datasets/document_pose/images/test/gplx_1794202636401_499751437511627297_2033087232165695992_05b594d5fe7d894f557b72d1eda3619c_jpg.rf.97d268ccb853685a4cdaf45a9c01e4b4.jpg")
img = cv2.imread(str(img_p))
pose_res = pose_det.detect(img, expected_type="gplx")
rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="gplx")
upright = _normalize_width(orient_res.image)
H, W = upright.shape[:2]

# Cắt chính xác vùng Họ tên: x từ 0.55 đến 0.88, y từ 0.33 đến 0.42
crop_name = upright[int(0.33*H):int(0.42*H), int(0.55*W):int(0.88*W)]
cv2.imwrite("cccd-reader-api-main/debug_output/crop_name_exact.jpg", crop_name)

print("Kích thước crop_name:", crop_name.shape)

# Thử các cấu hình EasyOCR và tiền xử lý
configs = {}

# 1. Gốc
configs["Original"] = crop_name

# 2. Grayscale
gray = cv2.cvtColor(crop_name, cv2.COLOR_BGR2GRAY)
configs["Gray"] = gray

# 3. CLAHE trên Gray
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
configs["CLAHE Gray"] = clahe.apply(gray)

# 4. Otsu threshold
_, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
configs["Otsu"] = thresh

# 5. Resize 2x Gray
configs["2x Gray"] = cv2.resize(gray, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

# 6. Resize 2x Color
configs["2x Color"] = cv2.resize(crop_name, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

# 7. Resize 1.5x Color
configs["1.5x Color"] = cv2.resize(crop_name, (0, 0), fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)

# 8. Unsharp Mask
gaussian = cv2.GaussianBlur(crop_name, (0, 0), 2.0)
unsharp = cv2.addWeighted(crop_name, 1.8, gaussian, -0.8, 0)
configs["Unsharp"] = unsharp

for name, im in configs.items():
    # readtext với các tham số khác nhau
    r1 = reader.readtext(im, detail=0)
    # thử contrast_ths thấp hơn
    r2 = reader.readtext(im, detail=0, contrast_ths=0.05, adjust_contrast=0.7)
    print(f"[{name:12s}] -> r1={r1} | r2={r2}")
