"""Chẩn đoán chi tiết vùng ROI và kết quả OCR thô cho date_of_birth và expiry_date trên 14 ảnh CCCD test.
Bảo mật: Không in PII thô (chỉ in độ dài/dạng chuỗi nếu cần, hoặc kiểm tra pattern).
"""

import os
import sys
import glob
from pathlib import Path
import numpy as np
import cv2

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.pipeline_pose import process_document_pose

test_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
cccd_imgs = sorted(list(test_dir.glob("cccd_*.jpg")))

print(f"Kiểm tra 14 ảnh CCCD test qua process_document_pose...")

for idx, p in enumerate(cccd_imgs, 1):
    img = cv2.imread(str(p))
    fn = p.name
    try:
        res = process_document_pose(img, mode="fast", document_type="cccd")
        dob = res.fields.get("date_of_birth")
        exp = res.fields.get("expiry_date")
        
        dob_val = dob.value if dob else None
        dob_raw = dob.raw_value if dob else None
        dob_valid = dob.valid if dob else False
        
        exp_val = exp.value if exp else None
        exp_raw = exp.raw_value if exp else None
        exp_valid = exp.valid if exp else False

        print(f"[{idx:02d}] {fn[:22]}... | DOB: clean='{dob_val}', raw='{dob_raw}', valid={dob_valid} | EXP: clean='{exp_val}', raw='{exp_raw}', valid={exp_valid}")
    except Exception as e:
        print(f"[{idx:02d}] {fn[:22]}... | Error: {e}")
