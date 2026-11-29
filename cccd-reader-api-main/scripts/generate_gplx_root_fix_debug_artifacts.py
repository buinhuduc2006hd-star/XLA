"""Xuất Visual Debug Artifacts cho GPLX Root Fix vào debug_output/gplx_root_fix/.
Tạo các ảnh trực quan hóa:
1. Ảnh nắn phẳng 856x540
2. Tất cả OCR Bounding Boxes
3. Static ROIs
4. Dynamic Anchors & Regions
5. JSON Candidate Summary
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.document_pose_detector import get_document_pose_detector
from services.document_rectifier import DocumentRectifier
from services.document_orientation import DocumentOrientationCorrector
from services.ocr_service import read_text, reader
from services.calibrated_rois import (
    RECTIFIED_BOX_GPLX_LICENSE_NUMBER,
    RECTIFIED_BOX_GPLX_FULL_NAME,
    RECTIFIED_BOX_GPLX_DATE_OF_BIRTH,
    RECTIFIED_BOX_GPLX_NATIONALITY,
    RECTIFIED_BOX_GPLX_ADDRESS,
    RECTIFIED_BOX_GPLX_CLASS,
    RECTIFIED_BOX_GPLX_EXPIRES,
    extract_gplx_layout_aware,
    extract_calibrated_gplx_fields_with_metadata,
    _normalize_width,
)
from services.pipeline_pose import process_document_pose


def main():
    img_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
    gt_file = API_DIR / "datasets" / "ground_truth_test_45.json"
    output_dir = API_DIR / "debug_output" / "gplx_root_fix"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    gplx_items = [
        (fn, data) for fn, data in gt_data.items()
        if data.get("card_type") == "gplx" and (img_dir / fn).exists()
    ]

    # Chọn 6 mẫu đại diện cho các vấn đề:
    # 02 (503002480167 prefix label)
    # 04 (address footer date leak)
    # 09 (523002480167 label)
    # 14 (DOB VIETNAM bleed)
    # 20 (Số GPLX layout)
    # 28 (Số GPLX 14 digits)
    sample_indices = [1, 3, 8, 13, 19, 27]  # 0-indexed corresponding to [02, 04, 09, 14, 20, 28]

    target_samples = [gplx_items[i] for i in sample_indices if i < len(gplx_items)]
    print(f"Bắt đầu xuất debug artifacts cho {len(target_samples)} mẫu GPLX tiêu biểu vào: {output_dir}")

    pose_detector = get_document_pose_detector()
    rectifier = DocumentRectifier()
    orient_corrector = DocumentOrientationCorrector()

    for sample_idx, (fn, gt) in enumerate(target_samples, 1):
        sample_id = fn.split(".")[0][:20]
        sample_sub_dir = output_dir / f"sample_{sample_idx:02d}_{sample_id}"
        sample_sub_dir.mkdir(parents=True, exist_ok=True)

        img_path = img_dir / fn
        orig_img = cv2.imread(str(img_path))
        if orig_img is None:
            continue

        # 1. Chạy pose + rectification + orientation để lấy ảnh chuẩn hóa
        det_res = pose_detector.detect(orig_img, expected_type="gplx")
        if not det_res.success:
            continue
        rect_res = rectifier.rectify_from_corners(orig_img, corners=det_res.corners, card_type="gplx", target_size=(856, 540))
        if not rect_res.success:
            continue
        orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="gplx", check_all_angles=True)
        rectified_img = orient_res.image
        if rectified_img is None:
            continue

        norm_rect = _normalize_width(rectified_img)
        h, w = norm_rect.shape[:2]

        # 1. Lưu ảnh rectified 856x540
        cv2.imwrite(str(sample_sub_dir / "01_rectified_856x540.png"), norm_rect)

        # 2. Vẽ tất cả OCR bounding boxes
        ocr_boxes_img = norm_rect.copy()
        ocr_results = reader.readtext(norm_rect)
        for poly, text, conf in ocr_results:
            pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(ocr_boxes_img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            bx, by = int(poly[0][0]), int(poly[0][1]) - 4
            cv2.putText(ocr_boxes_img, f"{text} ({conf:.2f})", (max(0, bx), max(12, by)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(sample_sub_dir / "02_all_ocr_boxes.png"), ocr_boxes_img)

        # 3. Vẽ Static ROIs
        static_rois_img = norm_rect.copy()
        static_rois = [
            ("license_number", RECTIFIED_BOX_GPLX_LICENSE_NUMBER, (0, 0, 255)),
            ("full_name", RECTIFIED_BOX_GPLX_FULL_NAME, (255, 0, 0)),
            ("date_of_birth", RECTIFIED_BOX_GPLX_DATE_OF_BIRTH, (0, 165, 255)),
            ("nationality", RECTIFIED_BOX_GPLX_NATIONALITY, (255, 255, 0)),
            ("address", RECTIFIED_BOX_GPLX_ADDRESS, (0, 255, 255)),
            ("class", RECTIFIED_BOX_GPLX_CLASS, (255, 0, 255)),
            ("expires", RECTIFIED_BOX_GPLX_EXPIRES, (128, 128, 0)),
        ]
        for name, (x1, y1, x2, y2), color in static_rois:
            px1, py1 = int(x1 * w), int(y1 * h)
            px2, py2 = int(x2 * w), int(y2 * h)
            cv2.rectangle(static_rois_img, (px1, py1), (px2, py2), color, 2)
            cv2.putText(static_rois_img, name, (px1, py1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        cv2.imwrite(str(sample_sub_dir / "03_static_rois.png"), static_rois_img)

        # 4. Trích xuất Dynamic Layout-Aware & Candidate metadata
        dyn_clean, dyn_raw = extract_gplx_layout_aware(norm_rect)
        cleaned_meta, raw_meta, needs_review = extract_calibrated_gplx_fields_with_metadata(norm_rect)

        # Vẽ Dynamic Region
        dyn_img = norm_rect.copy()
        # Vùng Info Block
        cv2.rectangle(dyn_img, (int(0.25 * w), int(0.18 * h)), (int(0.98 * w), int(0.92 * h)), (200, 200, 200), 1)
        # Chặn footer address
        cv2.line(dyn_img, (int(0.25 * w), int(0.645 * h)), (int(0.98 * w), int(0.645 * h)), (0, 0, 255), 2)
        cv2.putText(dyn_img, "ADDRESS FOOTER CUTOFF (y=0.645)", (int(0.26 * w), int(0.64 * h)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(sample_sub_dir / "04_dynamic_anchors_and_regions.png"), dyn_img)

        # 5. Lưu Candidate JSON Summary
        summary = {
            "sample_filename": fn,
            "ground_truth": gt,
            "dynamic_extracted": {
                "cleaned": dyn_clean,
                "raw": dyn_raw,
            },
            "final_extracted": {
                "cleaned": cleaned_meta,
                "raw": raw_meta,
                "needs_review": needs_review,
            },
        }
        with open(sample_sub_dir / "05_candidate_summary.json", "w", encoding="utf-8") as jf:
            json.dump(summary, jf, ensure_ascii=False, indent=2)

        print(f"  [OK] Đã xuất sample_{sample_idx:02d}: {sample_id}")

    print("Hoàn tất xuất visual debug artifacts!")


if __name__ == "__main__":
    main()
