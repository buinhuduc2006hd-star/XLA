"""Script đo Baseline Phase 12 cho 14 ảnh CCCD test trước khi sửa bất kỳ thuật toán nào."""

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
sys.path.insert(0, str(API_DIR))

from services.calibrated_rois import _normalize_width, extract_calibrated_cccd_fields_with_raw
from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.adaptive_extractor import compute_cer, compute_wer, is_exact_match

gt_path = API_DIR / "datasets/ground_truth_test_45.json"
with open(gt_path, "r", encoding="utf-8") as f:
    gt_all = json.load(f)

cccd_files = sorted([fn for fn, e in gt_all.items() if e.get("card_type") == "cccd"])

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()

print("=" * 70)
print(f"BƯỚC 1: ĐO BASELINE TRƯỚC KHI SỬA (14 ẢNH CCCD TEST)")
print("=" * 70)

baseline_records = []
stats = {
    "full_name": {"em": 0, "cer": [], "wer": []},
    "place_of_origin": {"em": 0, "cer": [], "wer": []},
    "residence": {"em": 0, "cer": [], "wer": []},
}
latencies = []

for idx, fn in enumerate(cccd_files, 1):
    gt = gt_all[fn]
    img_path = API_DIR / "datasets/document_pose/images/test" / fn
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        print(f"ERROR: Cannot read image {img_path}")
        continue

    t0 = time.time()
    t_pose0 = time.time()
    pose_res = pose_det.detect(img_bgr, conf=0.25)
    t_pose = (time.time() - t_pose0) * 1000

    t_rect0 = time.time()
    rect_res = rectifier.rectify_from_corners(img_bgr, pose_res.corners, card_type="cccd")
    t_rect = (time.time() - t_rect0) * 1000

    t_orient0 = time.time()
    orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="cccd")
    t_orient = (time.time() - t_orient0) * 1000

    norm_img = _normalize_width(orient_res.image)

    t_ocr0 = time.time()
    cleaned, raw = extract_calibrated_cccd_fields_with_raw(norm_img)
    t_ocr = (time.time() - t_ocr0) * 1000
    t_total = (time.time() - t0) * 1000
    latencies.append(t_total)

    sample_record = {
        "index": idx,
        "filename": fn,
        "tuning": gt.get("is_tuning_sample", False),
        "latencies": {
            "pose_ms": t_pose,
            "rect_ms": t_rect,
            "orient_ms": t_orient,
            "ocr_ms": t_ocr,
            "total_ms": t_total,
        },
        "fields": {},
    }

    print(f"\n[Sample {idx:02d}] {fn[:30]}... | Total={t_total:.1f}ms")
    for fld in ["full_name", "place_of_origin", "residence"]:
        gt_val = gt.get(fld, "")
        pred_val = cleaned.get(fld) or ""
        cer = compute_cer(pred_val, gt_val)
        wer = compute_wer(pred_val, gt_val)
        em = is_exact_match(pred_val, gt_val)

        stats[fld]["cer"].append(cer)
        stats[fld]["wer"].append(wer)
        if em:
            stats[fld]["em"] += 1

        sample_record["fields"][fld] = {
            "pred": pred_val,
            "gt": gt_val,
            "cer": cer,
            "wer": wer,
            "em": em,
        }
        em_str = "EM=YES" if em else f"EM=NO (CER={cer*100:5.1f}%, WER={wer*100:5.1f}%)"
        print(f"   {fld:16s} | {em_str:25s} | Pred: '{pred_val}'")

    baseline_records.append(sample_record)

out_file = API_DIR / "datasets/phase12_baseline_results.json"
with open(out_file, "w", encoding="utf-8") as f:
    json.dump({"baseline_records": baseline_records, "stats": {
        fld: {
            "em": stats[fld]["em"],
            "mean_cer": sum(stats[fld]["cer"]) / len(cccd_files),
            "mean_wer": sum(stats[fld]["wer"]) / len(cccd_files),
        }
        for fld in stats
    }, "mean_latency_ms": sum(latencies) / len(latencies)}, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 70)
print("=== TỔNG KẾT BASELINE BƯỚC 1 TRÊN 14 ẢNH CCCD TEST ===")
print("=" * 70)
n = len(cccd_files)
for fld in ["full_name", "place_of_origin", "residence"]:
    em_cnt = stats[fld]["em"]
    mean_cer = sum(stats[fld]["cer"]) / n
    mean_wer = sum(stats[fld]["wer"]) / n
    print(f"{fld:16s}: EM={em_cnt:2d}/{n} ({em_cnt/n*100:4.1f}%) | CER={mean_cer*100:5.2f}% | WER={mean_wer*100:5.2f}%")
print(f"Mean Latency Total : {sum(latencies)/len(latencies):.1f} ms")
print(f"Đã lưu kết quả Baseline vào {out_file}")
