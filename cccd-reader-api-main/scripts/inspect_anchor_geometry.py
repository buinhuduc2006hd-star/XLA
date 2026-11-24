"""Kiểm tra chi tiết tọa độ Bounding Boxes, Anchor và quan hệ không gian
giữa Nhãn và Giá trị cho trường full_name và address trên các mẫu tiêu biểu.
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

from services.pipeline_pose import get_document_rectifier, get_orientation_corrector, get_document_pose_detector
from services.ocr_service import reader


def inspect_samples():
    img_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
    gt_file = API_DIR / "datasets" / "ground_truth_test_45.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    gplx_items = [
        (fn, data) for fn, data in gt_data.items()
        if data.get("card_type") == "gplx" and (img_dir / fn).exists()
    ]

    pose_detector = get_document_pose_detector()
    rectifier = get_document_rectifier()
    orient = get_orientation_corrector()

    for idx in [1, 2, 5]:
        fn, gt = gplx_items[idx - 1]
        img = cv2.imread(str(img_dir / fn))
        pose_res = pose_detector.detect(img, expected_type="gplx")
        rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
        orient_res = orient.correct_orientation(rect_res.rectified_image, card_type="gplx", check_all_angles=True)
        rectified = orient_res.image
        h, w = rectified.shape[:2]

        dets = reader.readtext(rectified)
        print(f"\n=================== MẪU {idx} ({fn[:20]}...) ===================")
        for poly, txt, conf in dets:
            pts = np.array(poly)
            xmin = float(pts[:, 0].min() / w)
            xmax = float(pts[:, 0].max() / w)
            ymin = float(pts[:, 1].min() / h)
            ymax = float(pts[:, 1].max() / h)
            ymid = (ymin + ymax) / 2.0
            xmid = (xmin + xmax) / 2.0

            # Chỉ in các box ở dải ymid từ 0.25 đến 0.75
            if 0.25 <= ymid <= 0.75:
                print(f"y:[{ymin:.3f}-{ymax:.3f} | ymid={ymid:.3f}] x:[{xmin:.3f}-{xmax:.3f} | xmid={xmid:.3f}] | conf={conf:.2f} | '{txt}'")


if __name__ == "__main__":
    inspect_samples()
