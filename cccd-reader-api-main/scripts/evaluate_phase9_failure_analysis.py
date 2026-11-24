"""Script Đánh giá Độ chính xác OCR & Phân tích Nguyên nhân Thất bại (Phase 9).

Đo lường:
- Field Extraction Rate (%)
- Field Validation Rate (%)
- Field Exact Match Rate (%)
- Document Exact Match Rate (%)
- Character Error Rate (CER %)
- Word Error Rate (WER %)
- Phân tích chi tiết Tuning vs Held-out
- Phân loại lỗi gốc rễ (Root Cause Failure Taxonomy)
- Bảo vệ PII: Không in thông tin định danh ra log hoặc báo cáo công khai.
"""

import os
import sys
import time
import json
import unicodedata
from pathlib import Path
import numpy as np
import cv2

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.pipeline_pose import process_document_pose
from services.adaptive_extractor import CCCD_VALIDATORS, GPLX_VALIDATORS, is_exact_match


def normalize_str(s: str | None) -> str:
    if not s:
        return ""
    # Chuẩn hóa Unicode NFC và khoảng trắng
    s = unicodedata.normalize("NFC", str(s)).strip()
    return " ".join(s.split())


def levenshtein_dist(s1: str, s2: str) -> int:
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)
    dp = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        new_dp = [i + 1] + [0] * len(s2)
        for j, c2 in enumerate(s2):
            cost = 0 if c1 == c2 else 1
            new_dp[j + 1] = min(new_dp[j] + 1, dp[j + 1] + 1, dp[j] + cost)
        dp = new_dp
    return dp[len(s2)]


def compute_cer(gt: str, pred: str) -> float:
    gt_n = normalize_str(gt)
    pred_n = normalize_str(pred)
    if not gt_n:
        return 0.0 if not pred_n else 1.0
    dist = levenshtein_dist(gt_n, pred_n)
    return min(1.0, dist / len(gt_n))


def compute_wer(gt: str, pred: str) -> float:
    gt_words = normalize_str(gt).split()
    pred_words = normalize_str(pred).split()
    if not gt_words:
        return 0.0 if not pred_words else 1.0
    # Levenshtein trên token
    dp = list(range(len(pred_words) + 1))
    for i, w1 in enumerate(gt_words):
        new_dp = [i + 1] + [0] * len(pred_words)
        for j, w2 in enumerate(pred_words):
            cost = 0 if w1 == w2 else 1
            new_dp[j + 1] = min(new_dp[j] + 1, dp[j + 1] + 1, dp[j] + cost)
        dp = new_dp
    return min(1.0, dp[len(pred_words)] / len(gt_words))


def classify_failure(
    field_name: str,
    gt_val: str,
    raw_val: str | None,
    clean_val: str | None,
    is_valid: bool,
    rect_success: bool,
    orient_deg: int,
) -> str:
    """Phân loại nguyên nhân thất bại."""
    if not rect_success:
        return "POSE_RECTIFY_DEFORMATION"
    if clean_val and is_exact_match(clean_val, gt_val) and not is_valid:
        return "VALIDATOR_REJECTED"
    if raw_val and is_exact_match(raw_val, gt_val) and (not clean_val or not is_exact_match(clean_val, gt_val)):
        return "FIELD_CLEANER_ERROR"
    if not raw_val or len(raw_val.strip()) == 0:
        # Trường trống hoàn toàn: hoặc do ROI lệch hoặc do EasyOCR miss/preprocessing
        if field_name in ("expiry_date", "expiry", "license_class", "date_of_birth"):
            return "ROI_CUTOFF_OR_MISALIGNED"
        return "EASYOCR_MISRECOGNITION"
    # raw_val có nhưng nhận diện sai ký tự
    cer = compute_cer(gt_val, raw_val)
    if cer > 0.5:
        return "EASYOCR_MISRECOGNITION"
    return "PREPROCESSING_LOST_STROKES"


def evaluate_all(gt_path: Path, max_samples: int | None = None):
    with open(gt_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    test_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
    items = list(gt_data.items())
    if max_samples:
        items = items[:max_samples]

    modes = ["fast", "accurate"]
    results = {
        "cccd": {m: {"total_docs": 0, "doc_exact_matches": 0, "latencies": [], "fields": {}, "failures": []} for m in modes},
        "gplx": {m: {"total_docs": 0, "doc_exact_matches": 0, "latencies": [], "fields": {}, "failures": []} for m in modes},
    }

    print(f"Bắt đầu đánh giá {len(items)} ảnh trên 2 chế độ (Fast & Accurate)...")

    for item_idx, (fn, gt_entry) in enumerate(items, 1):
        card_type = gt_entry["card_type"]
        is_tune = gt_entry.get("is_tuning_sample", False)
        img_path = test_dir / fn
        if not img_path.exists():
            continue

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        validators = CCCD_VALIDATORS if card_type == "cccd" else GPLX_VALIDATORS
        field_names = list(validators.keys())

        print(f"[{item_idx:02d}/{len(items):02d}] {card_type.upper()} | {fn[:22]}... (Tuning: {is_tune})")

        for mode in modes:
            t0 = time.perf_counter()
            try:
                res = process_document_pose(img_bgr, mode=mode, document_type=card_type)
            except Exception as e:
                print(f"    Lỗi process_document_pose ({mode}): {e}")
                continue
            elapsed = time.perf_counter() - t0

            res_storage = results[card_type][mode]
            res_storage["total_docs"] += 1
            res_storage["latencies"].append(elapsed)

            doc_all_exact = True

            for fld in field_names:
                if fld not in res_storage["fields"]:
                    res_storage["fields"][fld] = {
                        "total": 0,
                        "extracted": 0,
                        "valid": 0,
                        "exact_match": 0,
                        "cer_sum": 0.0,
                        "wer_sum": 0.0,
                        "tuning_exact": 0,
                        "tuning_total": 0,
                        "heldout_exact": 0,
                        "heldout_total": 0,
                    }

                f_stat = res_storage["fields"][fld]
                f_stat["total"] += 1
                if is_tune:
                    f_stat["tuning_total"] += 1
                else:
                    f_stat["heldout_total"] += 1

                gt_val = gt_entry.get(fld, "")
                field_obj = res.fields.get(fld)
                clean_val = field_obj.value if field_obj else None
                raw_val = field_obj.raw_value if field_obj else None
                is_val = bool(field_obj.valid) if field_obj else False
                is_ext = bool(clean_val and str(clean_val).strip())

                if is_ext:
                    f_stat["extracted"] += 1
                if is_val:
                    f_stat["valid"] += 1

                is_em = bool(is_ext and is_exact_match(clean_val, gt_val))
                if is_em:
                    f_stat["exact_match"] += 1
                    if is_tune:
                        f_stat["tuning_exact"] += 1
                    else:
                        f_stat["heldout_exact"] += 1
                else:
                    doc_all_exact = False

                cer = compute_cer(gt_val, clean_val or "")
                wer = compute_wer(gt_val, clean_val or "")
                f_stat["cer_sum"] += cer
                f_stat["wer_sum"] += wer

                # Ghi nhận thất bại để phân tích Failure Analysis
                if not is_em:
                    fail_type = classify_failure(
                        fld,
                        gt_val,
                        raw_val,
                        clean_val,
                        is_val,
                        res.processing.rectification_success,
                        res.processing.orientation_degrees,
                    )
                    res_storage["failures"].append({
                        "filename": fn,
                        "is_tuning_sample": is_tune,
                        "field": fld,
                        "mode": mode,
                        "failure_type": fail_type,
                        "has_extracted": is_ext,
                        "is_valid": is_val,
                        "cer": round(cer, 3),
                        "wer": round(wer, 3),
                    })

            if doc_all_exact:
                res_storage["doc_exact_matches"] += 1

    return results


def summarize_and_save(results: dict, output_json: Path, output_md: Path):
    summary_report = {}

    for ctype in ["cccd", "gplx"]:
        summary_report[ctype] = {}
        for m in ["fast", "accurate"]:
            data = results[ctype][m]
            total_docs = data["total_docs"]
            if total_docs == 0:
                continue

            lats = np.array(data["latencies"])
            p50 = float(np.percentile(lats, 50))
            p95 = float(np.percentile(lats, 95))
            doc_em_rate = (data["doc_exact_matches"] / total_docs) * 100.0

            field_summary = {}
            tot_f = 0
            tot_ext = 0
            tot_val = 0
            tot_em = 0
            tot_cer = 0.0
            tot_wer = 0.0

            for fld, s in data["fields"].items():
                cnt = s["total"]
                ext_r = (s["extracted"] / cnt) * 100.0
                val_r = (s["valid"] / cnt) * 100.0
                em_r = (s["exact_match"] / cnt) * 100.0
                cer_m = (s["cer_sum"] / cnt) * 100.0
                wer_m = (s["wer_sum"] / cnt) * 100.0
                tune_em_r = (s["tuning_exact"] / s["tuning_total"] * 100.0) if s["tuning_total"] > 0 else 0.0
                held_em_r = (s["heldout_exact"] / s["heldout_total"] * 100.0) if s["heldout_total"] > 0 else 0.0

                field_summary[fld] = {
                    "extracted_rate": round(ext_r, 1),
                    "valid_rate": round(val_r, 1),
                    "exact_match_rate": round(em_r, 1),
                    "cer": round(cer_m, 1),
                    "wer": round(wer_m, 1),
                    "tuning_exact_rate": round(tune_em_r, 1),
                    "heldout_exact_rate": round(held_em_r, 1),
                }

                tot_f += cnt
                tot_ext += s["extracted"]
                tot_val += s["valid"]
                tot_em += s["exact_match"]
                tot_cer += s["cer_sum"]
                tot_wer += s["wer_sum"]

            # Phân loại failure
            failure_counts = {}
            for fail in data["failures"]:
                ftype = fail["failure_type"]
                failure_counts[ftype] = failure_counts.get(ftype, 0) + 1

            summary_report[ctype][m] = {
                "total_documents": total_docs,
                "p50_latency_sec": round(p50, 2),
                "p95_latency_sec": round(p95, 2),
                "document_exact_match_rate": round(doc_em_rate, 1),
                "overall_field_extraction_rate": round((tot_ext / tot_f) * 100.0, 1),
                "overall_field_validation_rate": round((tot_val / tot_f) * 100.0, 1),
                "overall_field_exact_match_rate": round((tot_em / tot_f) * 100.0, 1),
                "average_cer": round((tot_cer / tot_f) * 100.0, 1),
                "average_wer": round((tot_wer / tot_f) * 100.0, 1),
                "fields": field_summary,
                "failure_breakdown": failure_counts,
                "failure_details_count": len(data["failures"]),
            }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary_report, "raw_failures": {c: {m: results[c][m]["failures"] for m in ["fast", "accurate"]} for c in ["cccd", "gplx"]}}, f, ensure_ascii=False, indent=2)

    print(f"\nĐã lưu kết quả JSON: {output_json}")


def main():
    gt_path = API_DIR / "datasets" / "ground_truth_test_45.json"
    out_dir = API_DIR / "debug_output" / "phase9_evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "phase9_evaluation_report.json"
    out_md = out_dir / "phase9_evaluation_summary.md"

    # Đánh giá toàn bộ 45 ảnh (14 CCCD, 31 GPLX)
    results = evaluate_all(gt_path, max_samples=None)
    summarize_and_save(results, out_json, out_md)


if __name__ == "__main__":
    main()
