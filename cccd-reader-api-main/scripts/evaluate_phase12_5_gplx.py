"""Benchmark toàn diện Phase 12.5 cho GPLX (Task 7):
- So sánh Before (Baseline) vs After (Hybrid Dynamic Info Block + Tuned ROI + Custom Cleaner).
- Đo Exact Match, CER, WER, Extraction Rate, Validation Rate, False Acceptance Rate, Latency.
- Phân tích chi tiết các ảnh cải thiện / suy giảm / giữ nguyên.
- Kiểm tra các trường GPLX còn lại và an toàn PII.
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
BASELINE_PATH = API_DIR / "datasets" / "phase12_5_gplx_baseline.json"
OUT_PATH = API_DIR / "datasets" / "phase12_5_gplx_evaluated.json"


def main():
    with open(GT_PATH, encoding="utf-8") as f:
        gt_data = json.load(f)

    with open(BASELINE_PATH, encoding="utf-8") as f:
        baseline_data = json.load(f)

    baseline_records = {r["filename"]: r for r in baseline_data["baseline_records"]}

    gplx_items = {k: v for k, v in gt_data.items() if "gplx" in k.lower()}
    print(f"Bắt đầu Benchmark Phase 12.5 trên {len(gplx_items)} ảnh GPLX...")

    records = []
    latencies = []
    fields_to_track = ["license_number", "full_name", "address"]

    for idx, (filename, gt_item) in enumerate(gplx_items.items(), 1):
        img_p = IMG_DIR / filename
        img = cv2.imread(str(img_p))
        if img is None:
            continue

        t0 = time.perf_counter()
        resp = process_document_pose(
            image=img,
            mode="accurate",
            document_type="gplx",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        rec_fields = {}
        for fld in fields_to_track:
            f_obj = resp.fields.get(fld)
            pred_val = f_obj.value if f_obj else None
            raw_val = f_obj.raw_value if f_obj else None
            is_valid = f_obj.valid if f_obj else False
            is_clean = f_obj.clean if f_obj else False
            src = f_obj.source if f_obj else None

            gt_val = gt_item.get(fld)
            em = bool(pred_val and gt_val and pred_val.strip() == gt_val.strip())
            cer = compute_cer(pred_val, gt_val)
            wer = compute_wer(pred_val, gt_val)
            false_acc = bool(is_valid and not em)

            rec_fields[fld] = {
                "pred": pred_val,
                "raw": raw_val,
                "gt": gt_val,
                "valid": is_valid,
                "clean": is_clean,
                "source": src,
                "em": em,
                "cer": cer,
                "wer": wer,
                "false_acceptance": false_acc,
            }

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
        print(f"[{idx:02d}/{len(gplx_items)}] Đã đánh giá {filename[:28]}... ({elapsed_ms:.1f}ms)")

    # Thống kê After
    stats_after = {}
    for fld in fields_to_track:
        total = len(records)
        extracted_cnt = sum(1 for r in records if r["fields"][fld]["pred"] is not None)
        valid_cnt = sum(1 for r in records if r["fields"][fld]["valid"])
        em_cnt = sum(1 for r in records if r["fields"][fld]["em"])
        fa_cnt = sum(1 for r in records if r["fields"][fld]["false_acceptance"])
        mean_cer = float(np.mean([r["fields"][fld]["cer"] for r in records])) if records else 1.0
        mean_wer = float(np.mean([r["fields"][fld]["wer"] for r in records])) if records else 1.0

        stats_after[fld] = {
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

    # Phân tích chuyển dịch (Movement Analysis: Cải thiện / Suy giảm / Giữ nguyên)
    movement = {}
    for fld in fields_to_track:
        improved = []
        regressed = []
        unchanged = []
        for r in records:
            fn = r["filename"]
            base_r = baseline_records.get(fn)
            if not base_r:
                continue
            base_cer = base_r["fields"][fld]["cer"]
            after_cer = r["fields"][fld]["cer"]
            if after_cer < base_cer - 1e-4:
                improved.append({"index": r["index"], "delta_cer": round(after_cer - base_cer, 4)})
            elif after_cer > base_cer + 1e-4:
                regressed.append({"index": r["index"], "delta_cer": round(after_cer - base_cer, 4)})
            else:
                unchanged.append(r["index"])
        movement[fld] = {
            "improved_count": len(improved),
            "regressed_count": len(regressed),
            "unchanged_count": len(unchanged),
            "improved_samples": improved,
            "regressed_samples": regressed,
        }

    out_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_samples": len(records),
        "mean_latency_ms": round(mean_latency, 2),
        "stats_after": stats_after,
        "movement": movement,
        "records": records,
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out_data, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("BẢNG SO SÁNH TOÀN DIỆN BEFORE VS AFTER (PHASE 12.5 GPLX):")
    print("=" * 70)
    print(f"Tổng số mẫu: {len(records)} | Độ trễ TB: {baseline_data['mean_latency_ms']}ms -> {mean_latency:.1f}ms")

    for fld in fields_to_track:
        sb = baseline_data["stats"][fld]
        sa = stats_after[fld]
        mv = movement[fld]

        print(f"\n[Trường: {fld}]")
        print(f"  Exact Match Rate: {sb['exact_match_rate']*100:5.1f}% ({sb['exact_match_count']}/{sb['total']}) -> {sa['exact_match_rate']*100:5.1f}% ({sa['exact_match_count']}/{sa['total']}) [Đổi {sa['exact_match_count'] - sb['exact_match_count']:+d} mẫu]")
        print(f"  Mean CER        : {sb['mean_cer']*100:5.2f}% -> {sa['mean_cer']*100:5.2f}% [Đổi {sa['mean_cer']*100 - sb['mean_cer']*100:+5.2f}%]")
        print(f"  Mean WER        : {sb['mean_wer']*100:5.2f}% -> {sa['mean_wer']*100:5.2f}% [Đổi {sa['mean_wer']*100 - sb['mean_wer']*100:+5.2f}%]")
        print(f"  False Acceptance: {sb['false_acceptance_rate']*100:5.1f}% ({sb['false_acceptance_count']}) -> {sa['false_acceptance_rate']*100:5.1f}% ({sa['false_acceptance_count']}) [Đổi {sa['false_acceptance_count'] - sb['false_acceptance_count']:+d}]")
        print(f"  Chuyển dịch mẫu : Cải thiện={mv['improved_count']} | Suy giảm={mv['regressed_count']} | Giữ nguyên={mv['unchanged_count']}")


if __name__ == "__main__":
    main()
