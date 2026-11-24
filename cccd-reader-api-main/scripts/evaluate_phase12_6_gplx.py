"""Đánh giá chi tiết Phase 12.6 cho toàn bộ 31 ảnh GPLX test trong ground truth.
Sử dụng process_document_pose (E2E accurate mode) và so sánh trực tiếp với Phase 12.5 baseline.
Bảo mật: Không in PII thô của công dân ra ngoài mục đích chẩn đoán nội bộ.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.pipeline_pose import process_document_pose
from services.field_cleaner import has_label_contamination


def levenshtein_distance(s1: str, s2: str) -> int:
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]


def compute_cer(pred: str | None, gt: str | None) -> float:
    p = pred or ""
    g = gt or ""
    if not g:
        return 0.0 if not p else 1.0
    return min(1.0, levenshtein_distance(p, g) / len(g))


def compute_wer(pred: str | None, gt: str | None) -> float:
    p_words = (pred or "").split()
    g_words = (gt or "").split()
    if not g_words:
        return 0.0 if not p_words else 1.0
    m, n = len(p_words), len(g_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if p_words[i - 1].lower() == g_words[j - 1].lower() else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return min(1.0, dp[m][n] / len(g_words))


def main():
    print("=" * 75)
    print("XLA Phase 12.6 — GPLX Full Name & Address E2E Evaluation (31 mẫu test)")
    print("=" * 75)

    gt_file = API_DIR / "datasets" / "ground_truth_test_45.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    img_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
    debug_dir = API_DIR / "debug_output" / "phase12_6_gplx"
    debug_dir.mkdir(parents=True, exist_ok=True)

    gplx_items = [
        (fn, data) for fn, data in gt_data.items()
        if data.get("card_type") == "gplx" and (img_dir / fn).exists()
    ]
    print(f"Tổng số ảnh GPLX test tìm thấy: {len(gplx_items)}")

    # Đọc baseline Phase 12.5 nếu có
    baseline_file = API_DIR / "datasets" / "phase12_5_gplx_baseline.json"
    base_stats = {}
    if baseline_file.exists():
        with open(baseline_file, "r", encoding="utf-8") as f:
            base_data = json.load(f)
            base_stats = base_data.get("stats_after", {})

    fields_to_eval = [
        "license_number",
        "full_name",
        "date_of_birth",
        "nationality",
        "address",
        "license_class",
        "expiry",
    ]

    records = []
    latencies = []

    for idx, (filename, gt_item) in enumerate(gplx_items, 1):
        img_path = img_dir / filename
        img = cv2.imread(str(img_path))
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
        for fld in fields_to_eval:
            f_obj = resp.fields.get(fld)
            pred_val = f_obj.value if f_obj else None
            raw_val = f_obj.raw_value if f_obj else None
            is_valid = f_obj.valid if f_obj else False
            is_clean = f_obj.clean if f_obj else False
            src = f_obj.source if f_obj else None

            gt_val = gt_item.get(fld)
            em = bool(pred_val and gt_val and pred_val.strip().lower() == gt_val.strip().lower())
            cer = compute_cer(pred_val, gt_val)
            wer = compute_wer(pred_val, gt_val)
            false_acc = bool(is_valid and not em)
            has_contam = has_label_contamination(fld, pred_val)

            # Cross-field contamination
            cross_contam = False
            if fld in ("full_name", "address") and pred_val:
                if any(k in pred_val.lower() for k in ["giám đốc", "giam doc", "ngày 20", "ngay 20", "tháng 08", "27/03/2006"]):
                    cross_contam = True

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
                "has_contam": has_contam,
                "cross_contam": cross_contam,
            }

        records.append({
            "index": idx,
            "filename": filename,
            "is_tuning_sample": gt_item.get("is_tuning_sample", False),
            "latency_ms": elapsed_ms,
            "fields": rec_fields,
        })
        print(f"[{idx:02d}/{len(gplx_items)}] {filename[:25]}... | {elapsed_ms:.0f}ms | Lic: {rec_fields['license_number']['pred']} | Name: {rec_fields['full_name']['pred']} | Addr valid: {rec_fields['address']['valid']}")

    # Thống kê tổng hợp
    N = len(records)
    stats_phase12_6 = {}
    print("\n" + "=" * 90)
    print(f"KẾT QUẢ ĐÁNH GIÁ PHASE 12.6 TRÊN {N} MẪU GPLX TEST:")
    print("=" * 90)
    print(f"{'Trường':<18} | {'Exact Match':<12} | {'CER (%)':<10} | {'WER (%)':<10} | {'Valid Rate':<12} | {'FAR (%)':<10} | {'Contam (%)'}")
    print("-" * 90)

    for fld in fields_to_eval:
        extracted_cnt = sum(1 for r in records if r["fields"][fld]["pred"] is not None)
        valid_cnt = sum(1 for r in records if r["fields"][fld]["valid"])
        em_cnt = sum(1 for r in records if r["fields"][fld]["em"])
        fa_cnt = sum(1 for r in records if r["fields"][fld]["false_acceptance"])
        contam_cnt = sum(1 for r in records if r["fields"][fld]["has_contam"])
        cross_cnt = sum(1 for r in records if r["fields"][fld]["cross_contam"])
        mean_cer = float(np.mean([r["fields"][fld]["cer"] for r in records])) if records else 1.0
        mean_wer = float(np.mean([r["fields"][fld]["wer"] for r in records])) if records else 1.0

        em_pct = (em_cnt / N) * 100.0 if N else 0
        cer_pct = mean_cer * 100.0
        wer_pct = mean_wer * 100.0
        val_pct = (valid_cnt / N) * 100.0 if N else 0
        fa_pct = (fa_cnt / N) * 100.0 if N else 0
        contam_pct = (contam_cnt / N) * 100.0 if N else 0

        stats_phase12_6[fld] = {
            "total": N,
            "extracted_count": extracted_cnt,
            "extraction_rate": round(extracted_cnt / N, 4) if N else 0.0,
            "valid_count": valid_cnt,
            "validation_rate": round(valid_cnt / N, 4) if N else 0.0,
            "exact_match_count": em_cnt,
            "exact_match_rate": round(em_cnt / N, 4) if N else 0.0,
            "false_acceptance_count": fa_cnt,
            "false_acceptance_rate": round(fa_cnt / N, 4) if N else 0.0,
            "contamination_count": contam_cnt,
            "contamination_rate": round(contam_cnt / N, 4) if N else 0.0,
            "cross_contam_count": cross_cnt,
            "cross_contam_rate": round(cross_cnt / N, 4) if N else 0.0,
            "mean_cer": round(mean_cer, 4),
            "mean_wer": round(mean_wer, 4),
        }

        print(f"{fld:<18} | {em_pct:6.1f}% ({em_cnt:02d}/{N}) | {cer_pct:7.2f}% | {wer_pct:7.2f}% | {val_pct:7.1f}% ({valid_cnt:02d}/{N}) | {fa_pct:7.1f}% | {contam_pct:6.1f}%")

    # Lưu kết quả
    out_file = API_DIR / "datasets" / "phase12_6_gplx_evaluated.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "total_samples": N,
            "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
            "stats_phase12_6": stats_phase12_6,
            "records": records,
        }, f, ensure_ascii=False, indent=2)

    print("\nĐã lưu kết quả chi tiết tại:", out_file)


if __name__ == "__main__":
    main()
