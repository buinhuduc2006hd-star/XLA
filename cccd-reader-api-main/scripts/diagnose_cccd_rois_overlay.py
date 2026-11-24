"""Script Chẩn đoán ROI & Text Boxes trên 14 ảnh CCCD thực tế (Section 3).
- Vẽ các ROI tĩnh hiện tại (Full name, Place of origin, Residence Line 1 & Line 2)
- Chạy EasyOCR detection trên toàn vùng nội dung thẻ để lấy text bounding boxes thực tế
- Vẽ overlay so sánh giữa ROI tĩnh và vị trí text boxes thực tế
- Lưu ảnh debug overlay vào cccd-reader-api-main/debug_output/cccd_roi_diagnosis/ (được Git bỏ qua)
- Đánh giá độ phủ, cắt chữ, lẫn trường và độ chính xác Before trên 3 trường
- Bảo mật PII: Không in tên/địa chỉ thật ra console.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import easyocr
import numpy as np

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.calibrated_rois import (
    RECTIFIED_BOX_CCCD_FULL_NAME,
    RECTIFIED_BOX_CCCD_PLACE_OF_ORIGIN,
    RECTIFIED_BOX_CCCD_RESIDENCE_LINE_1,
    RECTIFIED_BOX_CCCD_RESIDENCE_LINE_2,
    _normalize_width,
)
from services.pipeline_pose import (
    get_document_rectifier,
    get_orientation_corrector,
    process_document_pose,
)
from services.document_pose_detector import get_document_pose_detector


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
    gt_n = " ".join(gt.strip().split())
    pred_n = " ".join(pred.strip().split()) if pred else ""
    if not gt_n:
        return 0.0 if not pred_n else 1.0
    return min(1.0, levenshtein_dist(gt_n, pred_n) / len(gt_n))


def compute_wer(gt: str, pred: str) -> float:
    gt_words = " ".join(gt.strip().split()).split()
    pred_words = " ".join(pred.strip().split()).split() if pred else []
    if not gt_words:
        return 0.0 if not pred_words else 1.0
    dp = list(range(len(pred_words) + 1))
    for i, w1 in enumerate(gt_words):
        new_dp = [i + 1] + [0] * len(pred_words)
        for j, w2 in enumerate(pred_words):
            cost = 0 if w1 == w2 else 1
            new_dp[j + 1] = min(new_dp[j] + 1, dp[j + 1] + 1, dp[j] + cost)
        dp = new_dp
    return min(1.0, dp[len(pred_words)] / len(gt_words))


def run_diagnosis():
    gt_path = API_DIR / "datasets" / "ground_truth_test_45.json"
    with open(gt_path, "r", encoding="utf-8") as f:
        gt_all = json.load(f)

    test_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
    cccd_files = sorted([fn for fn, entry in gt_all.items() if entry.get("card_type") == "cccd"])
    out_dir = API_DIR / "debug_output" / "cccd_roi_diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== BẮT ĐẦU CHẨN ĐOÁN {len(cccd_files)} ẢNH CCCD TEST THỰC TẾ ===")

    pose_det = get_document_pose_detector()
    rectifier = get_document_rectifier()
    orient_corrector = get_orientation_corrector()
    reader = easyocr.Reader(["vi", "en"], gpu=False)

    stats = {
        "full_name": {"em": 0, "cer": [], "wer": [], "bleed_count": 0, "cutoff_count": 0, "empty_count": 0},
        "place_of_origin": {"em": 0, "cer": [], "wer": [], "bleed_count": 0, "cutoff_count": 0, "empty_count": 0},
        "residence": {"em": 0, "cer": [], "wer": [], "bleed_count": 0, "cutoff_count": 0, "empty_count": 0},
    }

    for idx, fn in enumerate(cccd_files, 1):
        gt_entry = gt_all[fn]
        img_path = test_dir / fn
        if not img_path.exists():
            print(f"[{idx:02d}] File not found: {fn}")
            continue

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        # 1. Chạy pipeline hiện tại trên ảnh gốc img_bgr để lấy kết quả Before
        try:
            pipe_res = process_document_pose(img_bgr, document_type="cccd", mode="fast")
        except Exception as e:
            print(f"[{idx:02d}] {fn[:22]} - Pipeline failed: {e}")
            continue

        # 2. Lấy corners và nắn phẳng norm_img
        pose_res = pose_det.detect(img_bgr, conf=0.25)
        if pose_res.corners is None:
            continue
        rect_res = rectifier.rectify_from_corners(img_bgr, pose_res.corners, card_type="cccd")
        if not rect_res.success or rect_res.rectified_image is None:
            continue

        orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="cccd")
        norm_img = _normalize_width(orient_res.image)
        h, w = norm_img.shape[:2]

        # 3. Chạy EasyOCR detection trên toàn bộ khối thông tin bên phải (x: 0.25 -> 0.98, y: 0.40 -> 0.98)
        # để tìm vị trí text boxes thực tế
        x_block1, y_block1 = int(0.24 * w), int(0.40 * h)
        x_block2, y_block2 = int(0.99 * w), int(0.98 * h)
        info_block = norm_img[y_block1:y_block2, x_block1:x_block2]

        ocr_detections = reader.readtext(info_block)

        # 4. Tạo ảnh overlay debug
        overlay_img = norm_img.copy()

        # Vẽ Static ROIs (Màu xanh lá, xanh dương, cam, vàng)
        # Full name: (0.28, 0.555, 0.78, 0.640)
        fn_box = (
            int(RECTIFIED_BOX_CCCD_FULL_NAME[0] * w), int(RECTIFIED_BOX_CCCD_FULL_NAME[1] * h),
            int(RECTIFIED_BOX_CCCD_FULL_NAME[2] * w), int(RECTIFIED_BOX_CCCD_FULL_NAME[3] * h),
        )
        # Place of origin: (0.28, 0.71, 0.94, 0.84)
        po_box = (
            int(RECTIFIED_BOX_CCCD_PLACE_OF_ORIGIN[0] * w), int(RECTIFIED_BOX_CCCD_PLACE_OF_ORIGIN[1] * h),
            int(RECTIFIED_BOX_CCCD_PLACE_OF_ORIGIN[2] * w), int(RECTIFIED_BOX_CCCD_PLACE_OF_ORIGIN[3] * h),
        )
        # Residence line 1: (0.50, 0.81, 0.98, 0.90)
        r1_box = (
            int(RECTIFIED_BOX_CCCD_RESIDENCE_LINE_1[0] * w), int(RECTIFIED_BOX_CCCD_RESIDENCE_LINE_1[1] * h),
            int(RECTIFIED_BOX_CCCD_RESIDENCE_LINE_1[2] * w), int(RECTIFIED_BOX_CCCD_RESIDENCE_LINE_1[3] * h),
        )
        # Residence line 2: (0.28, 0.87, 0.96, 0.98)
        r2_box = (
            int(RECTIFIED_BOX_CCCD_RESIDENCE_LINE_2[0] * w), int(RECTIFIED_BOX_CCCD_RESIDENCE_LINE_2[1] * h),
            int(RECTIFIED_BOX_CCCD_RESIDENCE_LINE_2[2] * w), int(RECTIFIED_BOX_CCCD_RESIDENCE_LINE_2[3] * h),
        )

        # Vẽ các vùng tĩnh:
        cv2.rectangle(overlay_img, (fn_box[0], fn_box[1]), (fn_box[2], fn_box[3]), (0, 255, 0), 2)  # Xanh lá: Name
        cv2.putText(overlay_img, "ROI: Name", (fn_box[0], fn_box[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        cv2.rectangle(overlay_img, (po_box[0], po_box[1]), (po_box[2], po_box[3]), (255, 200, 0), 2)  # Xanh dương nhạt: Origin
        cv2.putText(overlay_img, "ROI: Origin", (po_box[0], po_box[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)

        cv2.rectangle(overlay_img, (r1_box[0], r1_box[1]), (r1_box[2], r1_box[3]), (0, 140, 255), 2)  # Cam: Res Line 1
        cv2.putText(overlay_img, "ROI: Res L1", (r1_box[0], r1_box[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1)

        cv2.rectangle(overlay_img, (r2_box[0], r2_box[1]), (r2_box[2], r2_box[3]), (0, 255, 255), 2)  # Vàng: Res Line 2
        cv2.putText(overlay_img, "ROI: Res L2", (r2_box[0], r2_box[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        # Vẽ các Text Boxes thực tế do EasyOCR phát hiện (Màu đỏ mỏng + box tọa độ)
        detected_text_boxes = []
        for box, txt, conf in ocr_detections:
            # Chuyển đổi tọa độ từ block về tọa độ norm_img
            pts = np.array(box, dtype=np.int32)
            pts[:, 0] += x_block1
            pts[:, 1] += y_block1
            cv2.polylines(overlay_img, [pts], isClosed=True, color=(0, 0, 255), thickness=1)

            # Tọa độ bounding box [y_min, y_max, x_min, x_max]
            bx_min, by_min = int(pts[:, 0].min()), int(pts[:, 1].min())
            bx_max, by_max = int(pts[:, 0].max()), int(pts[:, 1].max())
            detected_text_boxes.append((by_min, by_max, bx_min, bx_max, txt, conf))

        # Lưu ảnh debug
        debug_out_path = out_dir / f"overlay_sample_{idx:02d}.jpg"
        cv2.imwrite(str(debug_out_path), overlay_img)

        # 5. So sánh từng trường với Ground Truth
        print(f"\n[Mẫu {idx:02d}] {fn[:22]}... (Tuning={gt_entry.get('is_tuning_sample', False)}):")
        for fld in ["full_name", "place_of_origin", "residence"]:
            gt_val = gt_entry.get(fld, "")
            pred_fld = pipe_res.fields.get(fld)
            pred_val = (pred_fld.value or "") if pred_fld else ""
            raw_val = (pred_fld.raw_value or "") if pred_fld else ""

            cer = compute_cer(gt_val, pred_val)
            wer = compute_wer(gt_val, pred_val)
            is_em = (gt_val.strip() == pred_val.strip())

            stats[fld]["cer"].append(cer)
            stats[fld]["wer"].append(wer)
            if is_em:
                stats[fld]["em"] += 1
            if not pred_val or len(pred_val.strip()) == 0:
                stats[fld]["empty_count"] += 1

            # Phân tích nguyên nhân:
            issue = "OK"
            if not is_em:
                # Kiểm tra xem có dính nhãn hoặc trường khác không
                raw_up = (raw_val or "").upper()
                if fld == "full_name" and ("FULL NAME" in raw_up or "HỌ" in raw_up or "LEN" in raw_up):
                    issue = "LABEL_LEAKAGE"
                    stats[fld]["bleed_count"] += 1
                elif fld == "full_name" and any(d in raw_up for d in ["200", "199", "198", "NAM", "NU"]):
                    issue = "DOB_OR_GENDER_BLEED"
                    stats[fld]["bleed_count"] += 1
                elif fld == "place_of_origin" and ("QUÊ QUÁN" in raw_up or "PLACE" in raw_up or "ORIGIN" in raw_up or "VIỆT NAM" in raw_up):
                    issue = "LABEL_OR_NAT_BLEED"
                    stats[fld]["bleed_count"] += 1
                elif fld == "place_of_origin" and ("THÔN" in raw_up or "XÓM" in raw_up or "TỔ" in raw_up or "SỐ" in raw_up):
                    issue = "RESIDENCE_BLEED"
                    stats[fld]["bleed_count"] += 1
                elif fld == "residence" and ("PLACE" in raw_up or "RESIDENCE" in raw_up or "TRÚ" in raw_up):
                    issue = "LABEL_BLEED"
                    stats[fld]["bleed_count"] += 1
                elif fld == "residence" and ("031" in raw_up or "203" in raw_up):
                    issue = "EXPIRY_BLEED"
                    stats[fld]["bleed_count"] += 1
                elif len(pred_val) < len(gt_val) * 0.75:
                    issue = "TEXT_CUTOFF"
                    stats[fld]["cutoff_count"] += 1
                else:
                    issue = "OCR_CHAR_ERROR"

            print(
                f"   {fld:<15} | EM={'YES' if is_em else 'NO '} | CER={cer:.2f} | WER={wer:.2f} | "
                f"GT_len={len(gt_val):2d} | Pred_len={len(pred_val):2d} | Issue={issue}",
                flush=True,
            )

    print("\n" + "=" * 60, flush=True)
    print("=== TỔNG KẾT BASELINE BEFORE TRÊN 14 ẢNH CCCD TEST ===", flush=True)
    for fld in ["full_name", "place_of_origin", "residence"]:
        s = stats[fld]
        n = len(s["cer"])
        mean_cer = sum(s["cer"]) / n if n else 0.0
        mean_wer = sum(s["wer"]) / n if n else 0.0
        em_pct = (s["em"] / n) * 100.0 if n else 0.0
        print(
            f"{fld:<16}: EM={s['em']:2d}/{n:2d} ({em_pct:5.1f}%) | "
            f"Mean CER={mean_cer * 100:5.1f}% | Mean WER={mean_wer * 100:5.1f}% | "
            f"Bleed={s['bleed_count']} | Cutoff={s['cutoff_count']} | Empty={s['empty_count']}",
            flush=True,
        )
    print("=" * 60, flush=True)
    print(f"Ảnh debug overlay đã lưu tại: {out_dir}", flush=True)


if __name__ == "__main__":
    run_diagnosis()
