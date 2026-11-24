"""Xem text boxes của Sample 5, 8, 10, 11."""

import json, sys
from pathlib import Path
import cv2, easyocr, numpy as np

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
sys.path.insert(0, str(API_DIR))

from services.calibrated_rois import _normalize_width
from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector

gt_path = API_DIR / "datasets/ground_truth_test_45.json"
with open(gt_path) as f: gt_all = json.load(f)
cccd_files = sorted([fn for fn, e in gt_all.items() if e.get("card_type") == "cccd"])

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()
reader = easyocr.Reader(["vi", "en"], gpu=False)

for sample_idx in [4, 7, 9, 10]: # Samples 5, 8, 10, 11
    fn = cccd_files[sample_idx]
    print(f"\n=================== SAMPLE {sample_idx+1}: {fn[:25]} ===================")
    img_bgr = cv2.imread(str(API_DIR / "datasets/document_pose/images/test" / fn))
    pose_res = pose_det.detect(img_bgr, conf=0.25)
    rect_res = rectifier.rectify_from_corners(img_bgr, pose_res.corners, card_type="cccd")
    orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="cccd")
    norm_img = _normalize_width(orient_res.image)
    h, w = norm_img.shape[:2]

    y1, y2 = int(0.48 * h), int(0.98 * h)
    x1, x2 = int(0.24 * w), int(0.99 * w)
    info_block = norm_img[y1:y2, x1:x2]
    dets = reader.readtext(info_block)
    for b, t, c in dets:
        pts = np.array(b)
        bx_min = (pts[:, 0].min() + x1) / w
        bx_max = (pts[:, 0].max() + x1) / w
        by_min = (pts[:, 1].min() + y1) / h
        by_max = (pts[:, 1].max() + y1) / h
        by_mid = (by_min + by_max) / 2.0
        print(f"y: {by_min:.3f}-{by_max:.3f} (mid={by_mid:.3f}) | x: {bx_min:.3f}-{bx_max:.3f} | conf={c:.2f} | '{t}'")
