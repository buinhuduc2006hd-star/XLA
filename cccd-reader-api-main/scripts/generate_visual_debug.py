"""Xuất ảnh trực quan hóa chi tiết các Bounding Boxes của EasyOCR trên ảnh GPLX đã nắn phẳng 856x540.
Hỗ trợ vẽ:
- rectified.png
- name_roi_before.png vs name_roi_after.png
- address_roi_before.png vs address_roi_after.png
- all_text_boxes.png
- field_assignment.png
Bảo vệ PII: làm mờ ký tự thật hoặc chỉ vẽ khung hình học và mã định danh box.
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
from services.calibrated_rois import (
    RECTIFIED_BOX_GPLX_FULL_NAME,
    RECTIFIED_BOX_GPLX_ADDRESS,
    _normalize_width,
)
from services.ocr_service import reader


def generate_visual_debug():
    img_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
    gt_file = API_DIR / "datasets" / "ground_truth_test_45.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    gplx_items = [
        (fn, data) for fn, data in gt_data.items()
        if data.get("card_type") == "gplx" and (img_dir / fn).exists()
    ]

    out_dir = API_DIR / "debug_output" / "gplx_roi_root_fix"
    out_dir.mkdir(parents=True, exist_ok=True)

    pose_detector = get_document_pose_detector()
    rectifier = get_document_rectifier()
    orient = get_orientation_corrector()

    # Chọn mẫu 1 (hoặc mẫu 2 bị lỗi) để phân tích
    fn, gt = gplx_items[0]
    img = cv2.imread(str(img_dir / fn))
    pose_res = pose_detector.detect(img, expected_type="gplx")
    rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
    orient_res = orient.correct_orientation(rect_res.rectified_image, card_type="gplx", check_all_angles=True)
    rectified = orient_res.image  # 856 x 540
    h, w = rectified.shape[:2]

    # 1. Lưu rectified.png
    cv2.imwrite(str(out_dir / "rectified.png"), rectified)

    # 2. Chạy EasyOCR trên toàn bộ ảnh nắn phẳng (hoặc nửa dưới) để lấy mọi polygon
    dets = reader.readtext(rectified)

    # 3. Vẽ all_text_boxes.png
    all_boxes_img = rectified.copy()
    box_records = []

    for i, (poly, txt, conf) in enumerate(dets):
        pts = np.array(poly, dtype=np.int32)
        cv2.polylines(all_boxes_img, [pts], isClosed=True, color=(255, 128, 0), thickness=2)
        xmin = float(pts[:, 0].min() / w)
        xmax = float(pts[:, 0].max() / w)
        ymin = float(pts[:, 1].min() / h)
        ymax = float(pts[:, 1].max() / h)
        ymid = (ymin + ymax) / 2.0
        xmid = (xmin + xmax) / 2.0
        cv2.putText(
            all_boxes_img,
            f"#{i}",
            (int(pts[0][0]), int(pts[0][1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1,
        )
        box_records.append({
            "id": i,
            "text": txt,
            "conf": float(conf),
            "bbox": [round(xmin, 3), round(ymin, 3), round(round(xmax, 3)), round(ymax, 3)],
            "ymid": round(ymid, 3),
            "xmid": round(xmid, 3),
        })

    cv2.imwrite(str(out_dir / "all_text_boxes.png"), all_boxes_img)

    # 4. Vẽ name_roi_before vs after
    # Before: x1=0.54, y1=0.34, x2=0.90, y2=0.42
    # After: x1=0.40, y1=0.33, x2=0.92, y2=0.43 (mở rộng về trái để không mất họ)
    name_before_img = rectified.copy()
    bx1, by1, bx2, by2 = RECTIFIED_BOX_GPLX_FULL_NAME
    cv2.rectangle(name_before_img, (int(bx1 * w), int(by1 * h)), (int(bx2 * w), int(by2 * h)), (0, 0, 255), 2)
    cv2.putText(name_before_img, "Name ROI Before (x1=0.54)", (int(bx1 * w), int(by1 * h) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.imwrite(str(out_dir / "name_roi_before.png"), name_before_img)

    name_after_img = rectified.copy()
    ax1, ay1, ax2, ay2 = (0.42, 0.33, 0.92, 0.43)
    cv2.rectangle(name_after_img, (int(ax1 * w), int(ay1 * h)), (int(ax2 * w), int(ay2 * h)), (0, 255, 0), 2)
    cv2.putText(name_after_img, "Name ROI Expanded (x1=0.42)", (int(ax1 * w), int(ay1 * h) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite(str(out_dir / "name_roi_after.png"), name_after_img)

    # 5. Vẽ address_roi_before vs after
    addr_before_img = rectified.copy()
    abx1, aby1, abx2, aby2 = RECTIFIED_BOX_GPLX_ADDRESS
    cv2.rectangle(addr_before_img, (int(abx1 * w), int(aby1 * h)), (int(abx2 * w), int(aby2 * h)), (0, 0, 255), 2)
    cv2.putText(addr_before_img, "Address ROI Before", (int(abx1 * w), int(aby1 * h) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.imwrite(str(out_dir / "address_roi_before.png"), addr_before_img)

    addr_after_img = rectified.copy()
    # Tinh chỉnh address sau khi phân tích anchor
    aax1, aay1, aax2, aay2 = (0.34, 0.565, 0.95, 0.665)
    cv2.rectangle(addr_after_img, (int(aax1 * w), int(aay1 * h)), (int(aax2 * w), int(aay2 * h)), (0, 255, 0), 2)
    cv2.putText(addr_after_img, "Address ROI After", (int(aax1 * w), int(aay1 * h) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite(str(out_dir / "address_roi_after.png"), addr_after_img)

    # 6. Vẽ field_assignment.png:
    # Xanh: box thuộc giá trị trường
    # Đỏ: box bị loại vì thuộc trường khác / nhãn
    # Vàng: box không chắc chắn
    assign_img = rectified.copy()
    for b in box_records:
        i = b["id"]
        poly = dets[i][0]
        pts = np.array(poly, dtype=np.int32)
        ymid = b["ymid"]
        xmid = b["xmid"]
        txt = b["text"]

        # Phân loại box
        color = (0, 255, 255)  # Vàng mặc định
        label_tag = "UNKNOWN"

        if 0.26 <= ymid <= 0.36 and xmid >= 0.40:
            color = (0, 255, 0)
            label_tag = "LIC_NUM"
        elif 0.34 <= ymid <= 0.42 and xmid >= 0.50:
            color = (0, 255, 0)
            label_tag = "NAME_VAL"
        elif 0.34 <= ymid <= 0.42 and xmid < 0.50:
            color = (0, 0, 255)
            label_tag = "NAME_LBL"
        elif 0.40 <= ymid <= 0.52 and xmid >= 0.50:
            color = (0, 255, 0)
            label_tag = "DOB"
        elif 0.47 <= ymid <= 0.56:
            color = (0, 0, 255)
            label_tag = "NAT_LBL/VAL"
        elif 0.565 <= ymid <= 0.665 and xmid >= 0.40:
            color = (0, 255, 0)
            label_tag = "ADDR_VAL"
        elif 0.565 <= ymid <= 0.665 and xmid < 0.40:
            color = (0, 0, 255)
            label_tag = "ADDR_LBL"
        elif ymid >= 0.665:
            color = (0, 0, 255)
            label_tag = "ISSUE/SIGN"

        cv2.polylines(assign_img, [pts], isClosed=True, color=color, thickness=2)
        cv2.putText(
            assign_img,
            f"{label_tag}",
            (int(pts[0][0]), int(pts[0][1] - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            color,
            1,
        )

    cv2.imwrite(str(out_dir / "field_assignment.png"), assign_img)

    # Log PII-safe
    safe_log = []
    for b in box_records:
        safe_log.append({
            "box_id": b["id"],
            "conf": b["conf"],
            "bbox": b["bbox"],
            "ymid": b["ymid"],
        })
    with open(out_dir / "boxes_safe_log.json", "w", encoding="utf-8") as f:
        json.dump(safe_log, f, indent=2)

    print("Đã xuất toàn bộ ảnh debug và log tại:", out_dir)


if __name__ == "__main__":
    generate_visual_debug()
