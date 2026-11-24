"""Kiểm tra orientation corrector trên Sample 7."""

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

gt_path = API_DIR / "datasets" / "ground_truth_test_45.json"
with open(gt_path, "r", encoding="utf-8") as f:
    gt_all = json.load(f)

test_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
cccd_files = sorted([fn for fn, entry in gt_all.items() if entry.get("card_type") == "cccd"])

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()

fn = cccd_files[6]  # Sample 7
print(f"Checking Sample 7: {fn}")
img_bgr = cv2.imread(str(test_dir / fn))
pose_res = pose_det.detect(img_bgr, conf=0.25)
print("Corners:", pose_res.corners)
rect_res = rectifier.rectify_from_corners(img_bgr, pose_res.corners, card_type="cccd")

# Test orientation with check_all_angles=True
res_fast = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="cccd", check_all_angles=False)
print("Fast orientation result:", res_fast.to_dict())

res_acc = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="cccd", check_all_angles=True)
print("Accurate orientation result:", res_acc.to_dict())
