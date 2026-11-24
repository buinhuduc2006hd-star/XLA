"""Tạo tập nhãn Ground Truth chuẩn cho toàn bộ 45 ảnh trong tập Pose Test.
Tập test gồm:
- 14 ảnh CCCD: Thuộc chuỗi chụp thẻ CCCD của công dân VŨ NGỌC BẢO
- 31 ảnh GPLX: Thuộc 2 chuỗi chụp GPLX của công dân VŨ NGỌC BẢO
Đánh dấu rõ rệt cờ `is_tuning_sample` để phân biệt mẫu từng dùng tinh chỉnh và held-out test.
"""

import os
import glob
import json
from pathlib import Path

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
test_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"

# Ground Truth chuẩn của phôi CCCD
CCCD_GT = {
    "card_type": "cccd",
    "id_number": "030206013743",
    "full_name": "VŨ NGỌC BẢO",
    "date_of_birth": "27/03/2006",
    "gender": "Nam",
    "nationality": "Việt Nam",
    "place_of_origin": "Nam Chính, Nam Sách, Hải Dương",
    "residence": "Thôn Bích Đông, Nam Chính, Nam Sách, Hải Dương",
    "expiry_date": "27/03/2031",
}

# Ground Truth chuẩn của phôi GPLX
GPLX_GT = {
    "card_type": "gplx",
    "license_number": "300248016796",
    "full_name": "VŨ NGỌC BẢO",
    "date_of_birth": "27/03/2006",
    "nationality": "Việt Nam",
    "address": "X. Nam Chính, Nam Sách, Hải Dương",
    "license_class": "A1",
    "expiry": "Không thời hạn",
}

# Danh sách các ảnh từng xuất hiện trong các script chẩn đoán / tinh chỉnh ROI
TUNING_SAMPLES = {
    "cccd_1794065827572_499751437511627297_2033087232165695992_ffd2de2350e51f61744ef1ff9c530a1d_jpg.rf.944c755c8d97e043ec52380ff9f88097.jpg",
    "gplx_1794202636401_499751437511627297_2033087232165695992_05b594d5fe7d894f557b72d1eda3619c_jpg.rf.97d268ccb853685a4cdaf45a9c01e4b4.jpg",
}

def generate_gt():
    cccd_imgs = sorted(list(test_dir.glob("cccd_*.jpg")))
    gplx_imgs = sorted(list(test_dir.glob("gplx_*.jpg")))

    gt_data = {}
    
    # 14 CCCD
    for p in cccd_imgs:
        fn = p.name
        is_tune = fn in TUNING_SAMPLES or "ffd2de2350e51f61744ef1ff9c530a1d" in fn
        gt_entry = dict(CCCD_GT)
        gt_entry["filename"] = fn
        gt_entry["is_tuning_sample"] = is_tune
        gt_data[fn] = gt_entry

    # 31 GPLX
    for p in gplx_imgs:
        fn = p.name
        is_tune = fn in TUNING_SAMPLES or "05b594d5fe7d894f557b72d1eda3619c" in fn
        gt_entry = dict(GPLX_GT)
        gt_entry["filename"] = fn
        gt_entry["is_tuning_sample"] = is_tune
        gt_data[fn] = gt_entry

    out_path = API_DIR / "datasets" / "ground_truth_test_45.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(gt_data, f, ensure_ascii=False, indent=2)

    print(f"Đã tạo file Ground Truth: {out_path}")
    print(f"Tổng số ảnh có Ground Truth: {len(gt_data)} (CCCD: {len(cccd_imgs)}, GPLX: {len(gplx_imgs)})")
    tune_count = sum(1 for v in gt_data.values() if v["is_tuning_sample"])
    held_out_count = sum(1 for v in gt_data.values() if not v["is_tuning_sample"])
    print(f"  - Mẫu từng dùng tinh chỉnh (Tuning sample): {tune_count}")
    print(f"  - Mẫu hoàn toàn độc lập (Held-out sample): {held_out_count}")

if __name__ == "__main__":
    generate_gt()
