"""Thử nghiệm phân tích layout trên một mẫu CCCD đã nắn phẳng."""

import json
import sys
from pathlib import Path
import cv2
import easyocr
import numpy as np

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
sys.path.insert(0, str(API_DIR))

from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.calibrated_rois import _normalize_width

gt_path = API_DIR / "datasets" / "ground_truth_test_45.json"
with open(gt_path, "r", encoding="utf-8") as f:
    gt_all = json.load(f)

test_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
cccd_files = sorted([fn for fn, entry in gt_all.items() if entry.get("card_type") == "cccd"])
sample_fn = cccd_files[8]  # Mẫu 9
print(f"Testing sample 9: {sample_fn[:25]}...")

img_bgr = cv2.imread(str(test_dir / sample_fn))
pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()
reader = easyocr.Reader(["vi", "en"], gpu=False)

pose_res = pose_det.detect(img_bgr, conf=0.25)
rect_res = rectifier.rectify_from_corners(img_bgr, pose_res.corners, card_type="cccd")
orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="cccd")
norm_img = _normalize_width(orient_res.image)
h, w = norm_img.shape[:2]

# Cắt khối thông tin bên phải (y: 0.48 -> 0.98, x: 0.25 -> 0.99)
y1, y2 = int(0.48 * h), int(0.98 * h)
x1, x2 = int(0.24 * w), int(0.99 * w)
info_block = norm_img[y1:y2, x1:x2]

detections = reader.readtext(info_block)
print(f"=== DETECTED {len(detections)} TEXT BOXES IN CCCD INFO BLOCK ===")
for box, txt, conf in detections:
    pts = np.array(box)
    b_ymin = pts[:, 1].min() + y1
    b_ymax = pts[:, 1].max() + y1
    b_xmin = pts[:, 0].min() + x1
    b_xmax = pts[:, 0].max() + x1
    norm_y = b_ymin / h
    print(f"y={norm_y:.3f} (px: {b_ymin:3d}-{b_ymax:3d}) | x=({b_xmin:3d}-{b_xmax:3d}) | conf={conf:.2f} | text='{txt}'")
