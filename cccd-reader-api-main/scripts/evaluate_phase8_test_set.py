"""Script đánh giá độc lập (Independent Evaluation) cho Phase 8 trên test set.

Đo lường:
- Extraction Rate (Tỷ lệ trích xuất thành công có giá trị non-empty)
- Validation Rate (Tỷ lệ trường vượt qua bộ lọc validate_*)
- Latency (min, median / p50, p95)
- So sánh Fast Mode vs Accurate Mode trên tập test độc lập.
- Tuân thủ quy tắc bảo mật: KHÔNG in PII ra log / terminal.
"""

import os
import sys
import time
import glob
import numpy as np
import cv2

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
API_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if API_DIR not in sys.path:
    sys.path.insert(0, API_DIR)

from services.pipeline_pose import process_document_pose
from services.adaptive_extractor import CCCD_VALIDATORS, GPLX_VALIDATORS


def evaluate_samples(image_paths, card_type, mode="fast", max_count=5):
    validators = CCCD_VALIDATORS if card_type == "cccd" else GPLX_VALIDATORS
    total_fields_possible = 8 if card_type == "cccd" else 7

    selected_paths = image_paths[:max_count]
    print(f"\n--- Đánh giá {card_type.upper()} | Mode: {mode.upper()} | Số mẫu: {len(selected_paths)} ---")

    latencies = []
    total_extracted_fields = 0
    total_valid_fields = 0
    total_expected_fields = len(selected_paths) * total_fields_possible
    per_field_stats = {f: {"extracted": 0, "valid": 0} for f in validators}

    for idx, path in enumerate(selected_paths, 1):
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            continue

        t0 = time.perf_counter()
        res = process_document_pose(img_bgr, mode=mode, document_type=card_type)
        t_el = time.perf_counter() - t0
        latencies.append(t_el)

        extracted_cnt = 0
        valid_cnt = 0

        for fld in validators:
            field_obj = res.fields.get(fld)
            val = field_obj.value if field_obj else None
            is_valid = bool(field_obj.valid) if field_obj else False
            is_extracted = bool(val and str(val).strip())

            if is_extracted:
                extracted_cnt += 1
                per_field_stats[fld]["extracted"] += 1
            if is_valid:
                valid_cnt += 1
                per_field_stats[fld]["valid"] += 1

        total_extracted_fields += extracted_cnt
        total_valid_fields += valid_cnt

        print(f"  [Mẫu {idx:02d}] Trích xuất: {extracted_cnt}/{total_fields_possible} | "
              f"Hợp lệ: {valid_cnt}/{total_fields_possible} | Thời gian: {t_el:.2f}s")

    latencies_arr = np.array(latencies)
    extraction_rate = (total_extracted_fields / total_expected_fields) * 100.0 if total_expected_fields > 0 else 0
    validation_rate = (total_valid_fields / total_expected_fields) * 100.0 if total_expected_fields > 0 else 0
    p50 = np.percentile(latencies_arr, 50) if len(latencies_arr) > 0 else 0
    p95 = np.percentile(latencies_arr, 95) if len(latencies_arr) > 0 else 0

    print(f"==> KẾT QUẢ TỔNG QUAN ({card_type.upper()} {mode.upper()}):")
    print(f"  - Extraction Rate: {extraction_rate:.1f}% ({total_extracted_fields}/{total_expected_fields})")
    print(f"  - Validation Rate: {validation_rate:.1f}% ({total_valid_fields}/{total_expected_fields})")
    print(f"  - Latency: Min={latencies_arr.min():.2f}s | Median (p50)={p50:.2f}s | p95={p95:.2f}s")
    print("  - Thống kê chi tiết từng trường:")
    for fld, s in per_field_stats.items():
        print(f"    * {fld:16s}: Trích xuất={s['extracted']}/{len(selected_paths)} | Hợp lệ={s['valid']}/{len(selected_paths)}")

    return {
        "card_type": card_type,
        "mode": mode,
        "samples": len(selected_paths),
        "extraction_rate": extraction_rate,
        "validation_rate": validation_rate,
        "min_latency": float(latencies_arr.min()),
        "p50_latency": float(p50),
        "p95_latency": float(p95),
        "per_field": per_field_stats,
    }


def main():
    test_dir = os.path.join(API_DIR, "datasets", "document_pose", "images", "test")
    cccd_images = sorted(glob.glob(os.path.join(test_dir, "cccd_*.jpg")))
    gplx_images = sorted(glob.glob(os.path.join(test_dir, "gplx_*.jpg")))

    print(f"Tìm thấy {len(cccd_images)} ảnh CCCD và {len(gplx_images)} ảnh GPLX trong test set.")

    # Đánh giá 5 mẫu CCCD và 5 mẫu GPLX cho cả Fast và Accurate mode
    num_eval = 5

    res_cccd_fast = evaluate_samples(cccd_images, "cccd", mode="fast", max_count=num_eval)
    res_cccd_acc = evaluate_samples(cccd_images, "cccd", mode="accurate", max_count=num_eval)

    res_gplx_fast = evaluate_samples(gplx_images, "gplx", mode="fast", max_count=num_eval)
    res_gplx_acc = evaluate_samples(gplx_images, "gplx", mode="accurate", max_count=num_eval)

    print("\n" + "=" * 60)
    print("BẢNG TỔNG KẾT ĐÁNH GIÁ ĐỘC LẬP PHASE 8 (5 MẪU/LOẠI)")
    print("=" * 60)
    print(f"{'Loại & Mode':<20} | {'Extract Rate':<14} | {'Valid Rate':<12} | {'p50 Latency':<12} | {'p95 Latency':<12}")
    print("-" * 76)
    for r in [res_cccd_fast, res_cccd_acc, res_gplx_fast, res_gplx_acc]:
        tag = f"{r['card_type'].upper()} ({r['mode']})"
        print(f"{tag:<20} | {r['extraction_rate']:>11.1f}% | {r['validation_rate']:>10.1f}% | {r['p50_latency']:>10.2f}s | {r['p95_latency']:>10.2f}s")
    print("=" * 76)


if __name__ == "__main__":
    main()
