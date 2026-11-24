"""Xem chi tiết các text box của Sample 01, 04, 07."""

import json
import sys
from pathlib import Path
import cv2
import easyocr
import numpy as np

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
sys.path.insert(0, str(API_DIR))

from services.calibrated_rois import _normalize_width
from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector

gt_path = API_DIR / "datasets" / "ground_truth_test_45.json"
with open(gt_path, "r", encoding="utf-8") as f:
    gt_all = json.load(f)

test_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
cccd_files = sorted([fn for fn, entry in gt_all.items() if entry.get("card_type") == "cccd"])

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()
reader = easyocr.Reader(["vi", "en"], gpu=False)

for sample_idx in [0, 3, 6]:  # Samples 1, 4, 7
    fn = cccd_files[sample_idx]
    print(f"\n=================== SAMPLE {sample_idx+1}: {fn[:25]} ===================")
    img_bgr = cv2.imread(str(test_dir / fn))
    pose_res = pose_det.detect(img_bgr, conf=0.25)
    rect_res = rectifier.rectify_from_corners(img_bgr, pose_res.corners, card_type="cccd")
    orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="cccd")
    norm_img = _normalize_width(orient_res.image)
    h, w = norm_img.shape[:2]

    # Info block
    y1, y2 = int(0.48 * h), int(0.98 * h)
    x1, x2 = int(0.24 * w), int(0.99 * w)
    info_block = norm_img[y1:y2, x1:x2]

    detections = reader.readtext(info_block)
    for box, txt, conf in detections:
        pts = np.array(box)
        bx_min = (pts[:, 0].min() + x1) / w
        bx_max = (pts[:, 0].max() + x1) / w
        by_min = (pts[:, 1].min() + y1) / h
        by_max = (pts[:, 1].max() + y1) / h
        by_mid = (by_min + by_max) / 2.0
        print(f"y: {by_min:.3f}-{by_max:.3f} (mid={by_mid:.3f}) | x: {bx_min:.3f}-{bx_max:.3f} | conf={conf:.2f} | '{txt}'")
