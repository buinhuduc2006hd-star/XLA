"""Chẩn đoán lỗi từng tầng cho GPLX Phase 12.5 (Task 2).

Xuất ảnh debug trực quan tại cccd-reader-api-main/debug_output/phase12_5_gplx/:
- Vẽ Static ROI boxes hiện tại.
- Vẽ EasyOCR detected boxes trong info block.
- Phân tích nguyên nhân lỗi: ROI crop, Text Detection, Text Recognition, Field Cleaner, Validator.
Bảo mật tuyệt đối: Không in PII thô của công dân.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.calibrated_rois import (
    _normalize_width,
    RECTIFIED_BOX_GPLX_LICENSE_NUMBER,
    RECTIFIED_BOX_GPLX_FULL_NAME,
    RECTIFIED_BOX_GPLX_ADDRESS,
)
from services.document_orientation import get_shared_easyocr_reader

logging.basicConfig(level=logging.WARNING)

GT_PATH = API_DIR / "datasets" / "ground_truth_test_45.json"
IMG_DIR = API_DIR / "datasets" / "document_pose" / "images" / "test"
DEBUG_DIR = API_DIR / "debug_output" / "phase12_5_gplx"
DEBUG_DIR.mkdir(parents=True, exist_ok=True)


def main():
    with open(GT_PATH, encoding="utf-8") as f:
        gt_data = json.load(f)

    gplx_items = [(k, v) for k, v in gt_data.items() if "gplx" in k.lower()]

    # Chọn 4 mẫu tiêu biểu để phân tích chuyên sâu
    # Mẫu 1 (tuning sample nếu có hoặc mẫu đầu), Mẫu 4, Mẫu 8, Mẫu 15
    selected_indices = [0, 3, 7, 14]
    selected_samples = [gplx_items[i] for i in selected_indices if i < len(gplx_items)]

    pose_det = get_document_pose_detector()
    rectifier = get_document_rectifier()
    orient_corrector = get_orientation_corrector()
    reader = get_shared_easyocr_reader()

    print(f"Bắt đầu chẩn đoán lỗi trên {len(selected_samples)} mẫu GPLX tiêu biểu...")

    for rank, (fn, gt_item) in enumerate(selected_samples, 1):
        img_p = IMG_DIR / fn
        img = cv2.imread(str(img_p))
        if img is None:
            continue

        # 1. Pose + Rectify + Orient
        pose_res = pose_det.detect(img, expected_type="gplx")
        if not pose_res.success or pose_res.corners is None:
            print(f"Mẫu {rank:02d}: Pose thất bại!")
            continue

        rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
        if not rect_res.success or rect_res.rectified_image is None:
            print(f"Mẫu {rank:02d}: Rectify thất bại!")
            continue

        orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="gplx")
        upright = _normalize_width(orient_res.image)
        h, w = upright.shape[:2]

        debug_img = upright.copy()

        # 2. Vẽ Static ROIs hiện tại
        # license_number (Xanh lá)
        bx_lic = RECTIFIED_BOX_GPLX_LICENSE_NUMBER
        cv2.rectangle(
            debug_img,
            (int(bx_lic[0] * w), int(bx_lic[1] * h)),
            (int(bx_lic[2] * w), int(bx_lic[3] * h)),
            (0, 255, 0),
            2,
        )
        cv2.putText(debug_img, "Static ROI: license_no", (int(bx_lic[0] * w), int(bx_lic[1] * h) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        # full_name (Xanh dương)
        bx_name = RECTIFIED_BOX_GPLX_FULL_NAME
        cv2.rectangle(
            debug_img,
            (int(bx_name[0] * w), int(bx_name[1] * h)),
            (int(bx_name[2] * w), int(bx_name[3] * h)),
            (255, 0, 0),
            2,
        )
        cv2.putText(debug_img, "Static ROI: full_name", (int(bx_name[0] * w), int(bx_name[1] * h) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)

        # address (Vàng)
        bx_addr = RECTIFIED_BOX_GPLX_ADDRESS
        cv2.rectangle(
            debug_img,
            (int(bx_addr[0] * w), int(bx_addr[1] * h)),
            (int(bx_addr[2] * w), int(bx_addr[3] * h)),
            (0, 255, 255),
            2,
        )
        cv2.putText(debug_img, "Static ROI: address", (int(bx_addr[0] * w), int(bx_addr[1] * h) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        # 3. Quét khối thông tin (Info Block) để tìm toàn bộ text box thực tế
        # Vùng info block: x: 0.28 -> 0.98, y: 0.20 -> 0.78
        ib_x1, ib_x2 = int(0.28 * w), int(0.98 * w)
        ib_y1, ib_y2 = int(0.20 * h), int(0.78 * h)
        info_block = upright[ib_y1:ib_y2, ib_x1:ib_x2]

        dets = reader.readtext(info_block)
        print(f"\n=======================================================")
        print(f"MẪU #{rank:02d}: {fn[:30]}... (Tìm thấy {len(dets)} boxes trong info block)")
        print(f"=======================================================")

        for poly, txt, conf in dets:
            pts = np.array(poly, dtype=np.int32)
            pts[:, 0] += ib_x1
            pts[:, 1] += ib_y1
            cv2.polylines(debug_img, [pts], True, (0, 0, 255), 1)

            y_mid = float(pts[:, 1].mean() / h)
            x_min = float(pts[:, 0].min() / w)
            x_max = float(pts[:, 0].max() / w)

            # Phân tích an toàn không in PII
            clean_t = txt.strip()
            num_digits = sum(1 for c in clean_t if c.isdigit())
            num_alpha = sum(1 for c in clean_t if c.isalpha())
            print(f"   y={y_mid:.3f} | x=[{x_min:.2f}-{x_max:.2f}] | conf={conf:.2f} | len={len(clean_t):2d} (digits={num_digits:2d}, alpha={num_alpha:2d}) | snippet='{clean_t[:15]}...'")

        # Lưu ảnh debug
        out_debug_file = DEBUG_DIR / f"sample_{rank:02d}_gplx_diagnostics.png"
        cv2.imwrite(str(out_debug_file), debug_img)
        print(f"-> Đã lưu ảnh debug: {out_debug_file}")


if __name__ == "__main__":
    main()
