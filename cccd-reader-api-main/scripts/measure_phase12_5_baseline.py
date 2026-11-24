"""Đo lường Baseline Phase 12.5 cho 3 trường GPLX: license_number, full_name, address.

Chạy trên 31 ảnh GPLX trong ground_truth_test_45.json.
Bảo mật: Không in PII thô của công dân ra console log.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.pipeline_pose import process_document_pose
from services.adaptive_extractor import compute_cer, compute_wer

logging.basicConfig(level=logging.WARNING)

GT_PATH = API_DIR / "datasets" / "ground_truth_test_45.json"
IMG_DIR = API_DIR / "datasets" / "document_pose" / "images" / "test"
OUT_PATH = API_DIR / "datasets" / "phase12_5_gplx_baseline.json"


def main():
    with open(GT_PATH, encoding="utf-8") as f:
        gt_data = json.load(f)

    gplx_items = {k: v for k, v in gt_data.items() if "gplx" in k.lower()}
    print(f"Bắt đầu đo Baseline Phase 12.5 trên {len(gplx_items)} ảnh GPLX...")

    records = []
    latencies = []

    fields_to_track = ["license_number", "full_name", "address"]

    for idx, (filename, gt_item) in enumerate(gplx_items.items(), 1):
        img_path = IMG_DIR / filename
        if not img_path.exists():
            print(f"[{idx:02d}] THIẾU FILE: {filename}")
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[{idx:02d}] LỖI ĐỌC ẢNH: {filename}")
            continue

        t0 = time.perf_counter()
        try:
            resp = process_document_pose(
                image=img,
                mode="accurate",
                document_type="gplx",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)
        except Exception as e:
            print(f"[{idx:02d}] LỖI PIPELINE ({filename}): {e}")
            continue

        rec_fields = {}
        for fld in fields_to_track:
            field_obj = resp.fields.get(fld)
            pred_val = field_obj.value if field_obj else None
            raw_val = field_obj.raw_value if field_obj else None
            is_valid = field_obj.valid if field_obj else False
            is_clean = field_obj.clean if field_obj else False
            source = field_obj.source if field_obj else None

            gt_val = gt_item.get(fld)

            em = bool(pred_val and gt_val and pred_val.strip() == gt_val.strip())
            cer = compute_cer(pred_val, gt_val)
            wer = compute_wer(pred_val, gt_val)

            # False Acceptance: Validator trả True nhưng nội dung sai (pred != gt)
            false_acceptance = bool(is_valid and not em)

            rec_fields[fld] = {
                "pred": pred_val,
                "raw": raw_val,
                "gt": gt_val,
                "valid": is_valid,
                "clean": is_clean,
                "source": source,
                "em": em,
                "cer": cer,
                "wer": wer,
                "false_acceptance": false_acceptance,
            }

        # Kiểm tra thêm 4 trường GPLX còn lại để theo dõi tổng thể
        other_fields = {}
        for fld in ["date_of_birth", "nationality", "license_class", "expiry"]:
            f_obj = resp.fields.get(fld)
            p_val = f_obj.value if f_obj else None
            g_val = gt_item.get(fld)
            em_other = bool(p_val and g_val and p_val.strip() == g_val.strip())
            other_fields[fld] = {
                "pred": p_val,
                "gt": g_val,
                "valid": f_obj.valid if f_obj else False,
                "em": em_other,
                "cer": compute_cer(p_val, g_val),
            }

        records.append({
            "index": idx,
            "filename": filename,
            "is_tuning_sample": gt_item.get("is_tuning_sample", False),
            "latency_ms": elapsed_ms,
            "fields": rec_fields,
            "other_fields": other_fields,
        })
        print(f"[{idx:02d}/{len(gplx_items)}] Đã xong {filename[:28]}... ({elapsed_ms:.1f}ms)")

    # Tổng hợp thống kê
    stats = {}
    for fld in fields_to_track:
        total = len(records)
        extracted_cnt = sum(1 for r in records if r["fields"][fld]["pred"] is not None)
        valid_cnt = sum(1 for r in records if r["fields"][fld]["valid"])
        em_cnt = sum(1 for r in records if r["fields"][fld]["em"])
        fa_cnt = sum(1 for r in records if r["fields"][fld]["false_acceptance"])
        mean_cer = float(np.mean([r["fields"][fld]["cer"] for r in records])) if records else 1.0
        mean_wer = float(np.mean([r["fields"][fld]["wer"] for r in records])) if records else 1.0

        stats[fld] = {
            "total": total,
            "extracted_count": extracted_cnt,
            "extraction_rate": round(extracted_cnt / total, 4) if total else 0.0,
            "valid_count": valid_cnt,
            "validation_rate": round(valid_cnt / total, 4) if total else 0.0,
            "exact_match_count": em_cnt,
            "exact_match_rate": round(em_cnt / total, 4) if total else 0.0,
            "false_acceptance_count": fa_cnt,
            "false_acceptance_rate": round(fa_cnt / total, 4) if total else 0.0,
            "mean_cer": round(mean_cer, 4),
            "mean_wer": round(mean_wer, 4),
        }

    mean_latency = float(np.mean(latencies)) if latencies else 0.0

    output_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_samples": len(records),
        "mean_latency_ms": round(mean_latency, 2),
        "stats": stats,
        "baseline_records": records,
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("KẾT QUẢ BASELINE PHASE 12.5 CHO GPLX:")
    print("=" * 60)
    print(f"Tổng số ảnh: {len(records)} | Độ trễ trung bình: {mean_latency:.1f} ms")
    for fld, s in stats.items():
        print(f"\n--- Trường: {fld} ---")
        print(f"  Extraction Rate : {s['extraction_rate']*100:.1f}% ({s['extracted_count']}/{s['total']})")
        print(f"  Validation Rate : {s['validation_rate']*100:.1f}% ({s['valid_count']}/{s['total']})")
        print(f"  Exact Match Rate: {s['exact_match_rate']*100:.1f}% ({s['exact_match_count']}/{s['total']})")
        print(f"  False Acceptance: {s['false_acceptance_rate']*100:.1f}% ({s['false_acceptance_count']}/{s['total']})")
        print(f"  Mean CER        : {s['mean_cer']*100:.2f}%")
        print(f"  Mean WER        : {s['mean_wer']*100:.2f}%")
    print(f"\nĐã lưu kết quả baseline vào: {OUT_PATH}")


if __name__ == "__main__":
    main()
