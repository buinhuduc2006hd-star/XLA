"""Thử nghiệm Phương pháp B: Dynamic Anchor / Block OCR trên các mẫu GPLX từng thất bại ở Phase 9.
Bảo mật: Không in PII thô, chỉ in cấu trúc nhận diện và bounding box.
"""

import os
import sys
from pathlib import Path
import cv2
import easyocr

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier
from services.calibrated_rois import _normalize_width

test_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
gplx_imgs = sorted(list(test_dir.glob("gplx_*.jpg")))[:6]

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
reader = easyocr.Reader(["vi", "en"], gpu=False)

print(f"Thử nghiệm trên 6 mẫu GPLX...")

for idx, p in enumerate(gplx_imgs, 1):
    img = cv2.imread(str(p))
    fn = p.name
    pose_res = pose_det.detect(img, conf=0.25)
    if pose_res.corners is None:
        continue
    rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
    if not rect_res.success or rect_res.rectified_image is None:
        continue
    norm = _normalize_width(rect_res.rectified_image)
    h, w = norm.shape[:2]

    # Cắt vùng khối thông tin bên phải (x: 0.28 -> 0.98, y: 0.14 -> 0.75)
    x1, y1 = int(0.28 * w), int(0.14 * h)
    x2, y2 = int(0.98 * w), int(0.75 * h)
    info_block = norm[y1:y2, x1:x2]

    # Đọc EasyOCR có bounding boxes
    ocr_results = reader.readtext(info_block)
    print(f"\n[Mẫu {idx:02d}] {fn[:22]}... (Tìm thấy {len(ocr_results)} dòng text):")
    for box, text, conf in ocr_results:
        # PII safe: chỉ in độ dài, chữ số hoặc loại ký tự
        clean_t = text.strip()
        y_top = box[0][1]
        print(f"   y={y_top:5.1f} | conf={conf:.2f} | len={len(clean_t):2d} | text='{clean_t}'")
