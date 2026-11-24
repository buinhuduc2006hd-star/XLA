"""Chẩn đoán chi tiết các trường GPLX trên tập test set (31 ảnh).
Bảo mật: Không in PII thô, chỉ in trường nào thành công/thất bại và nguyên nhân.
"""

import os
import sys
from pathlib import Path
import cv2

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.pipeline_pose import process_document_pose
from services.adaptive_extractor import GPLX_VALIDATORS

test_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
gplx_imgs = sorted(list(test_dir.glob("gplx_*.jpg")))

print(f"Kiểm tra {len(gplx_imgs)} ảnh GPLX test qua process_document_pose (Fast Mode)...")

field_success = {f: 0 for f in GPLX_VALIDATORS}
field_fail_reasons = {f: {} for f in GPLX_VALIDATORS}

for idx, p in enumerate(gplx_imgs, 1):
    img = cv2.imread(str(p))
    fn = p.name
    try:
        res = process_document_pose(img, mode="fast", document_type="gplx")
        for fld in GPLX_VALIDATORS:
            f_obj = res.fields.get(fld)
            val = f_obj.value if f_obj else None
            is_val = f_obj.valid if f_obj else False
            raw = f_obj.raw_value if f_obj else None

            if val and is_val:
                field_success[fld] += 1
            else:
                reason = "EMPTY" if not raw else f"RAW_NOK: {str(raw)[:15]}"
                field_fail_reasons[fld][reason] = field_fail_reasons[fld].get(reason, 0) + 1
    except Exception as e:
        print(f"  [{idx:02d}] Error: {e}")

print("\n=== THỐNG KÊ KẾT QUẢ GPLX FAST MODE (31 ẢNH) ===")
for fld, succ in field_success.items():
    rate = (succ / len(gplx_imgs)) * 100.0
    print(f"  * {fld:16s}: {succ:02d}/{len(gplx_imgs)} ({rate:.1f}%)")
    print(f"    Thất bại: {field_fail_reasons[fld]}")
