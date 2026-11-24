"""Test line clustering on all 14 samples."""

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

def cluster_into_lines(boxes):
    # Sort boxes primarily by vertical center
    boxes_sorted = sorted(boxes, key=lambda b: b["ymid"])
    lines = []
    current_line = []
    current_y = None
    for b in boxes_sorted:
        if current_y is None:
            current_line.append(b)
            current_y = b["ymid"]
        elif abs(b["ymid"] - current_y) < 0.032:
            current_line.append(b)
            # Update running average ymid
            current_y = sum(x["ymid"] for x in current_line) / len(current_line)
        else:
            current_line.sort(key=lambda x: x["xmin"])
            lines.append(current_line)
            current_line = [b]
            current_y = b["ymid"]
    if current_line:
        current_line.sort(key=lambda x: x["xmin"])
        lines.append(current_line)
    return lines

for idx, fn in enumerate(cccd_files, 1):
    print(f"\n=================== SAMPLE {idx:02d}: {fn[:22]} ===================")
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

    boxes = []
    for poly, txt, conf in dets:
        txt = txt.strip()
        if not txt: continue
        pts = np.array(poly)
        bx_min = (pts[:, 0].min() + x1) / w
        bx_max = (pts[:, 0].max() + x1) / w
        by_min = (pts[:, 1].min() + y1) / h
        by_max = (pts[:, 1].max() + y1) / h
        boxes.append({
            "text": txt, "conf": conf,
            "xmin": bx_min, "xmax": bx_max,
            "ymin": by_min, "ymax": by_max,
            "ymid": (by_min + by_max) / 2.0,
        })

    # Exclude bottom-left noise
    boxes_filtered = [
        b for b in boxes
        if not (b["ymid"] > 0.85 and b["xmax"] < 0.35)
        and not (b["ymid"] < 0.52 and b["xmax"] < 0.35)
    ]

    lines = cluster_into_lines(boxes_filtered)
    for l_idx, line in enumerate(lines):
        line_y = sum(b["ymid"] for b in line) / len(line)
        line_str = " | ".join(f"'{b['text']}'" for b in line)
        print(f"   Line {l_idx:02d} (y={line_y:.3f}): {line_str}")
