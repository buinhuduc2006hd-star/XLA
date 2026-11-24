"""Chẩn đoán truy vết nguồn gốc giá trị full_name và address trên 31 mẫu GPLX test:
Xác định chính xác nhánh trích xuất: Static ROI vs Dynamic Layout-Aware vs Fallback.
Bảo mật: Không in PII ra console.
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
    extract_calibrated_gplx_fields_with_raw,
    extract_gplx_layout_aware,
    _ocr_region_smart,
    RECTIFIED_BOX_GPLX_FULL_NAME,
    RECTIFIED_BOX_GPLX_ADDRESS,
    _normalize_width,
)
from services.field_cleaner import has_label_contamination, clean_gplx_address, clean_full_name
from services.adaptive_extractor import (
    validate_address,
    validate_full_name,
    _extract_single_pose_fallback_field,
    POSE_FALLBACK_ROIS_GPLX,
)


def diagnose():
    gt_file = API_DIR / "datasets" / "ground_truth_test_45.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    img_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
    gplx_items = [
        (fn, data) for fn, data in gt_data.items()
        if data.get("card_type") == "gplx" and (img_dir / fn).exists()
    ]

    pose_detector = get_document_pose_detector()
    rectifier = get_document_rectifier()
    orient = get_orientation_corrector()

    print(f"Tổng số ảnh GPLX cần chẩn đoán: {len(gplx_items)}")

    results = []

    # Chạy trên 5 mẫu đầu tiên để phân tích chi tiết cơ chế
    for idx, (filename, gt_item) in enumerate(gplx_items[:5], 1):
        img_path = img_dir / filename
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # 1. Pose + Rectify + Orient
        pose_res = pose_detector.detect(img, expected_type="gplx")
        if not pose_res.success:
            print(f"[{idx}] Pose failed: {filename}")
            continue

        rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
        if not rect_res.success:
            print(f"[{idx}] Rectify failed: {filename}")
            continue

        orient_res = orient.correct_orientation(rect_res.rectified_image, card_type="gplx", check_all_angles=True)
        upright = orient_res.image
        norm_img = _normalize_width(upright)

        # 2. Static ROI
        name_cand = _ocr_region_smart(norm_img, "full_name", RECTIFIED_BOX_GPLX_FULL_NAME, return_candidate=True)
        raw_static_name = " ".join(name_cand.parts) if name_cand.parts else ""
        cl_static_name, _, _ = clean_full_name(raw_static_name, lines=name_cand.lines)

        addr_cand = _ocr_region_smart(norm_img, "address", RECTIFIED_BOX_GPLX_ADDRESS, return_candidate=True)
        raw_static_addr = " ".join(addr_cand.parts) if addr_cand.parts else ""
        cl_static_addr, _, _ = clean_gplx_address(raw_static_addr, lines=addr_cand.lines)

        # 3. Dynamic Layout-Aware
        dyn_clean, dyn_raw = extract_gplx_layout_aware(norm_img)
        dyn_name = dyn_clean.get("full_name")
        dyn_addr = dyn_clean.get("address")

        # 4. Fallback simulation
        # Kiểm tra nếu static và dyn đều không đạt validate_address
        fb_addr = _extract_single_pose_fallback_field(norm_img, "gplx", "address")
        fb_addr_contam = has_label_contamination("address", fb_addr) if fb_addr else False

        # Kiểm tra contamination
        static_addr_contam = has_label_contamination("address", cl_static_addr) if cl_static_addr else False
        dyn_addr_contam = has_label_contamination("address", dyn_addr) if dyn_addr else False

        static_name_contam = has_label_contamination("full_name", cl_static_name) if cl_static_name else False
        dyn_name_contam = has_label_contamination("full_name", dyn_name) if dyn_name else False

        # Kiểm tra xem x1=0.54 có cắt mất chữ đầu không
        # Crop thử nghiệm vùng mở rộng x1=0.43
        wide_name_box = (0.43, 0.32, 0.93, 0.44)
        wide_name_cand = _ocr_region_smart(norm_img, "full_name", wide_name_box, return_candidate=True)
        raw_wide_name = " ".join(wide_name_cand.parts) if wide_name_cand.parts else ""

        results.append({
            "idx": idx,
            "filename": filename,
            "name": {
                "static_raw": raw_static_name,
                "static_clean": cl_static_name,
                "static_contam": static_name_contam,
                "dyn_raw": dyn_raw.get("full_name"),
                "dyn_clean": dyn_name,
                "dyn_contam": dyn_name_contam,
                "wide_raw": raw_wide_name,
            },
            "address": {
                "static_raw": raw_static_addr,
                "static_clean": cl_static_addr,
                "static_contam": static_addr_contam,
                "dyn_raw": dyn_raw.get("address"),
                "dyn_clean": dyn_addr,
                "dyn_contam": dyn_addr_contam,
                "fb_raw": fb_addr,
                "fb_contam": fb_addr_contam,
            }
        })

    out_file = API_DIR / "debug_output" / "diagnose_gplx_root.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Đã lưu kết quả chẩn đoán tại: {out_file}")


if __name__ == "__main__":
    diagnose()
