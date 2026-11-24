"""Crop và kiểm tra vị trí thực tế của trường expiry_date trên ảnh nắn phẳng 856x540.
Lưu ảnh crop vào debug_output/phase9_evaluation/crops/ để xem vị trí tọa độ.
"""

import os
import sys
from pathlib import Path
import cv2

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier
from services.calibrated_rois import _normalize_width

test_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
out_dir = API_DIR / "debug_output" / "phase9_evaluation" / "crops"
out_dir.mkdir(parents=True, exist_ok=True)

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()

cccd_imgs = sorted(list(test_dir.glob("cccd_*.jpg")))[:5]

for idx, p in enumerate(cccd_imgs, 1):
    img = cv2.imread(str(p))
    pose_res = pose_det.detect(img, conf=0.25)
    if pose_res.corners is None:
        continue
    rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="cccd")
    if not rect_res.success or rect_res.rectified_image is None:
        continue
    norm = _normalize_width(rect_res.rectified_image)
    h, w = norm.shape[:2]

    # Cắt vùng góc dưới bên trái rộng hơn: x in [0.0, 0.40], y in [0.70, 1.0]
    x1, y1, x2, y2 = int(0.0 * w), int(0.70 * h), int(0.42 * w), int(1.0 * h)
    broad_crop = norm[y1:y2, x1:x2]
    out_crop_path = out_dir / f"sample_{idx:02d}_bottom_left.jpg"
    cv2.imwrite(str(out_crop_path), broad_crop)

    # Cắt cả vùng current ROI: (0.06, 0.86, 0.35, 0.96)
    rx1, ry1, rx2, ry2 = int(0.06 * w), int(0.86 * h), int(0.35 * w), int(0.96 * h)
    roi_crop = norm[ry1:ry2, rx1:rx2]
    out_roi_path = out_dir / f"sample_{idx:02d}_roi_current.jpg"
    cv2.imwrite(str(out_roi_path), roi_crop)

print("Đã lưu các ảnh crop kiểm tra vào:", out_dir)
