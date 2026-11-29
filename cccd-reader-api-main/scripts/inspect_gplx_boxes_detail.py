"""Kiểm tra cấu trúc boxes trong right info block trên các ảnh lỗi [02, 04, 09, 14, 15, 17, 19, 20, 23, 24, 28].
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.document_pose_detector import get_document_pose_detector
from services.document_rectifier import DocumentRectifier
from services.document_orientation import get_shared_easyocr_reader


def main():
    img_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
    gt_file = API_DIR / "datasets" / "ground_truth_test_45.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    gplx_items = [
        (fn, data) for fn, data in gt_data.items()
        if data.get("card_type") == "gplx" and (img_dir / fn).exists()
    ]

    detector = get_document_pose_detector()
    rectifier = DocumentRectifier()
    reader = get_shared_easyocr_reader()

    sample_indices = [2, 4, 9, 14, 15, 17, 19, 20, 23, 24, 28]

    for s_idx in sample_indices:
        fn, gt = gplx_items[s_idx - 1]
        img = cv2.imread(str(img_dir / fn))
        pose_res = detector.detect(img)
        rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
        rect_img = rect_res.rectified_image
        h, w = rect_img.shape[:2]

        # Info block x: 0.25 - 0.98, y: 0.15 - 0.95
        x1, x2 = int(0.25 * w), int(0.98 * w)
        y1, y2 = int(0.18 * h), int(0.92 * h)
        info_block = rect_img[y1:y2, x1:x2]

        dets = reader.readtext(info_block)
        print(f"\n=================== SAMPLE [{s_idx:02d}] {fn[:20]} ===================")
        print(f"GT: Lic={gt.get('license_number')} | Name={gt.get('full_name')} | DOB={gt.get('date_of_birth')} | Addr={gt.get('address')}")
        for poly, txt, conf in dets:
            pts = np.array(poly)
            bx_min = float((pts[:, 0].min() + x1) / w)
            bx_max = float((pts[:, 0].max() + x1) / w)
            by_min = float((pts[:, 1].min() + y1) / h)
            by_max = float((pts[:, 1].max() + y1) / h)
            ymid = (by_min + by_max) / 2.0
            xmid = (bx_min + bx_max) / 2.0
            print(f"  y=[{by_min:.3f}-{by_max:.3f}] x=[{bx_min:.3f}-{bx_max:.3f}] conf={conf:.2f} | '{txt}'")

if __name__ == "__main__":
    main()
