"""Script kiểm tra các danh tính (identities) trong tập test (45 ảnh).
Mục đích: Xác định xem 45 ảnh test gồm bao nhiêu phôi thẻ/người khác nhau.
Bảo mật: Mã hóa SHA-256 các chuỗi nhận diện để bảo vệ PII, không in PII thô ra màn hình.
"""

import os
import sys
import glob
import hashlib
import numpy as np
import cv2

API_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if API_DIR not in sys.path:
    sys.path.insert(0, API_DIR)

from services.pipeline_pose import process_document_pose


def anonymize(val: str) -> str:
    if not val:
        return "EMPTY"
    return hashlib.sha256(val.strip().encode("utf-8")).hexdigest()[:8]


def main():
    test_dir = os.path.join(API_DIR, "datasets", "document_pose", "images", "test")
    cccd_imgs = sorted(glob.glob(os.path.join(test_dir, "cccd_*.jpg")))
    gplx_imgs = sorted(glob.glob(os.path.join(test_dir, "gplx_*.jpg")))

    print(f"Tổng số ảnh test: CCCD={len(cccd_imgs)}, GPLX={len(gplx_imgs)}")

    # Kiểm tra CCCD
    cccd_id_hashes = set()
    cccd_name_hashes = set()
    print("\n--- Kiểm tra 14 ảnh CCCD test ---")
    for idx, p in enumerate(cccd_imgs, 1):
        img = cv2.imread(p)
        fn = os.path.basename(p)
        try:
            res = process_document_pose(img, mode="fast", document_type="cccd")
            id_val = res.fields.get("id_number").value if res.fields.get("id_number") else None
            name_val = res.fields.get("full_name").value if res.fields.get("full_name") else None
            id_h = anonymize(id_val)
            name_h = anonymize(name_val)
            if id_val:
                cccd_id_hashes.add(id_h)
            if name_val:
                cccd_name_hashes.add(name_h)
            print(f"  [{idx:02d}] {fn[:25]}... -> ID_Hash: {id_h}, Name_Hash: {name_h}")
        except Exception as e:
            print(f"  [{idx:02d}] {fn[:25]}... -> Lỗi: {e}")

    # Kiểm tra GPLX
    gplx_id_hashes = set()
    gplx_name_hashes = set()
    print("\n--- Kiểm tra 31 ảnh GPLX test ---")
    for idx, p in enumerate(gplx_imgs, 1):
        img = cv2.imread(p)
        fn = os.path.basename(p)
        try:
            res = process_document_pose(img, mode="fast", document_type="gplx")
            lic_val = res.fields.get("license_number").value if res.fields.get("license_number") else None
            name_val = res.fields.get("full_name").value if res.fields.get("full_name") else None
            lic_h = anonymize(lic_val)
            name_h = anonymize(name_val)
            if lic_val:
                gplx_id_hashes.add(lic_h)
            if name_val:
                gplx_name_hashes.add(name_h)
            print(f"  [{idx:02d}] {fn[:25]}... -> Lic_Hash: {lic_h}, Name_Hash: {name_h}")
        except Exception as e:
            print(f"  [{idx:02d}] {fn[:25]}... -> Lỗi: {e}")

    print("\n=== TỔNG KẾT DANH TÍNH TẬP TEST ===")
    print(f"CCCD: Số ID Hash độc nhất: {len(cccd_id_hashes)} {list(cccd_id_hashes)}")
    print(f"CCCD: Số Name Hash độc nhất: {len(cccd_name_hashes)} {list(cccd_name_hashes)}")
    print(f"GPLX: Số License Hash độc nhất: {len(gplx_id_hashes)} {list(gplx_id_hashes)}")
    print(f"GPLX: Số Name Hash độc nhất: {len(gplx_name_hashes)} {list(gplx_name_hashes)}")


if __name__ == "__main__":
    main()
