"""Chẩn đoán chi tiết từng trường GPLX trên 31 mẫu test để xác định nguồn gốc lỗi.
Không ghi PII đầy đủ, chỉ in mẫu lỗi và phân loại nguyên nhân.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.pipeline_pose import process_document_pose
from services.field_cleaner import has_label_contamination, clean_gplx_address, clean_full_name
from services.calibrated_rois import (
    extract_calibrated_gplx_fields_with_metadata,
    extract_gplx_layout_aware,
    _extract_gplx_license_from_text,
    _normalize_width,
    RECTIFIED_BOX_GPLX_LICENSE_NUMBER,
    RECTIFIED_BOX_GPLX_FULL_NAME,
    RECTIFIED_BOX_GPLX_DATE_OF_BIRTH,
    RECTIFIED_BOX_GPLX_ADDRESS,
)


def main():
    img_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
    gt_file = API_DIR / "datasets" / "ground_truth_test_45.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    gplx_items = [
        (fn, data) for fn, data in gt_data.items()
        if data.get("card_type") == "gplx" and (img_dir / fn).exists()
    ]

    print(f"Tổng số ảnh GPLX test: {len(gplx_items)}")
    
    # Duyệt từng ảnh và chạy pipeline chính thức
    for idx, (fn, gt) in enumerate(gplx_items, 1):
        img_path = img_dir / fn
        img = cv2.imread(str(img_path))
        res = process_document_pose(img, document_type="gplx", mode="accurate")
        fields = res.fields

        f_lic = fields.get("license_number")
        f_name = fields.get("full_name")
        f_dob = fields.get("date_of_birth")
        f_addr = fields.get("address")

        p_lic = getattr(f_lic, "value", None)
        v_lic = getattr(f_lic, "valid", False)
        rev_lic = getattr(f_lic, "needs_review", False)

        p_name = getattr(f_name, "value", None)
        v_name = getattr(f_name, "valid", False)
        rev_name = getattr(f_name, "needs_review", False)

        p_dob = getattr(f_dob, "value", None)
        v_dob = getattr(f_dob, "valid", False)
        rev_dob = getattr(f_dob, "needs_review", False)

        p_addr = getattr(f_addr, "value", None)
        v_addr = getattr(f_addr, "valid", False)
        rev_addr = getattr(f_addr, "needs_review", False)

        gt_lic = gt.get("license_number")
        gt_name = gt.get("full_name")
        gt_dob = gt.get("date_of_birth")
        gt_addr = gt.get("address")

        lic_ok = (p_lic == gt_lic)
        dob_ok = (p_dob == gt_dob)

        issues = []
        if not lic_ok:
            issues.append(f"LIC_DIFF(pred={p_lic}, gt={gt_lic}, v={v_lic})")
        if not v_name:
            issues.append(f"NAME_INVALID(pred={p_name})")
        if not dob_ok or not v_dob:
            issues.append(f"DOB_ISSUE(pred={p_dob}, gt={gt_dob}, v={v_dob})")
        if not v_addr:
            issues.append(f"ADDR_INVALID(pred={p_addr})")
        if has_label_contamination("address", p_addr or ""):
            issues.append("ADDR_LABEL_CONTAM")
        if any(w in (p_addr or "").lower() for w in ["giám đốc", "ngày", "quốc tịch", "việt nam"]):
            issues.append("ADDR_CROSS_CONTAM")

        print(f"[{idx:02d}] {fn[:25]}... -> Issues: {issues if issues else 'CLEAN'}")
        if issues:
            print(f"     Lic: '{p_lic}' | Name: '{p_name}' | DOB: '{p_dob}' | Addr: '{p_addr}'")

if __name__ == "__main__":
    main()
