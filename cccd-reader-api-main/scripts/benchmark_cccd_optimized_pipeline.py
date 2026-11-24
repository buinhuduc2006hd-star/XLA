"""Benchmark script comparing Before vs After for CCCD 3 fields optimization."""

import json, sys
from pathlib import Path
import cv2, numpy as np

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

print(f"=================================================================")
print(f"BENCHMARK PIPELINE CCCD HYBRID (14 TEST SAMPLES)")
print(f"=================================================================")

stats = {
    "full_name": {"em": 0, "cer": [], "wer": []},
    "place_of_origin": {"em": 0, "cer": [], "wer": []},
    "residence": {"em": 0, "cer": [], "wer": []},
}

for idx, fn in enumerate(cccd_files, 1):
    gt = gt_all[fn]
    img_bgr = cv2.imread(str(API_DIR / "datasets/document_pose/images/test" / fn))
    pose_res = pose_det.detect(img_bgr, conf=0.25)
    rect_res = rectifier.rectify_from_corners(img_bgr, pose_res.corners, card_type="cccd")
    orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="cccd")
    norm_img = _normalize_width(orient_res.image)

    cleaned, raw = extract_calibrated_cccd_fields_with_raw(norm_img)

    print(f"\n[Sample {idx:02d}] {fn[:25]}... (Tuning={gt.get('is_tuning_sample', False)})")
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
        em_str = "EM=YES" if em else f"EM=NO (CER={cer*100:.1f}%, WER={wer*100:.1f}%)"
        print(f"   {fld:16s} | {em_str:24s} | GT_len={len(gt_val)} | Pred_len={len(pred_val)}")

print("\n" + "=" * 65)
print("=== TỔNG KẾT PIPELINE CCCD SAU TỐI ƯU (AFTER) TRÊN 14 ẢNH TEST ===")
print("=" * 65)
n = len(cccd_files)
for fld in ["full_name", "place_of_origin", "residence"]:
    em_cnt = stats[fld]["em"]
    mean_cer = sum(stats[fld]["cer"]) / n
    mean_wer = sum(stats[fld]["wer"]) / n
    print(f"{fld:16s}: EM={em_cnt:2d}/{n} ({em_cnt/n*100:4.1f}%) | CER={mean_cer*100:5.2f}% | WER={mean_wer*100:5.2f}%")
