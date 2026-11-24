"""Script chẩn đoán chi tiết và xuất ảnh debug cho Bước 2 Phase 12 (Sample 01, 05, 08, 11)."""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
sys.path.insert(0, str(API_DIR))

from services.calibrated_rois import _normalize_width, _cluster_boxes_into_lines, _RE_LA_RES_START
from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.ocr_service import reader

gt_path = API_DIR / "datasets/ground_truth_test_45.json"
with open(gt_path, "r", encoding="utf-8") as f:
    gt_all = json.load(f)

cccd_files = sorted([fn for fn, e in gt_all.items() if e.get("card_type") == "cccd"])
debug_dir = API_DIR / "debug_output/phase12_diagnostics"
debug_dir.mkdir(parents=True, exist_ok=True)

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()

target_indices = [1, 5, 8, 11]

print("=" * 70)
print("BƯỚC 2: CHẨN ĐOÁN CHI TIẾT VÀ XUẤT ẢNH DEBUG (SAMPLE 01, 05, 08, 11)")
print("=" * 70)

for idx in target_indices:
    fn = cccd_files[idx - 1]
    gt = gt_all[fn]
    img_path = API_DIR / "datasets/document_pose/images/test" / fn
    img_bgr = cv2.imread(str(img_path))

    pose_res = pose_det.detect(img_bgr, conf=0.25)
    rect_res = rectifier.rectify_from_corners(img_bgr, pose_res.corners, card_type="cccd")
    orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="cccd")
    norm_img = _normalize_width(orient_res.image)
    h, w = norm_img.shape[:2]

    y1, y2 = int(0.48 * h), int(0.98 * h)
    x1, x2 = int(0.24 * w), int(0.99 * w)
    info_block = norm_img[y1:y2, x1:x2]

    dets = reader.readtext(info_block)
    boxes = []
    for poly, txt, conf in dets:
        txt = txt.strip()
        if not txt:
            continue
        pts = np.array(poly)
        bx_min = float((pts[:, 0].min() + x1) / w)
        bx_max = float((pts[:, 0].max() + x1) / w)
        by_min = float((pts[:, 1].min() + y1) / h)
        by_max = float((pts[:, 1].max() + y1) / h)
        boxes.append({
            "text": txt,
            "conf": float(conf),
            "xmin": bx_min,
            "xmax": bx_max,
            "ymin": by_min,
            "ymax": by_max,
            "ymid": (by_min + by_max) / 2.0,
            "poly": pts,  # poly in info_block coords
        })

    boxes_filtered = [
        b for b in boxes
        if not (b["ymid"] > 0.85 and b["xmax"] < 0.35)
        and not (b["ymid"] < 0.52 and b["xmax"] < 0.35)
    ]
    lines = _cluster_boxes_into_lines(boxes_filtered)

    print(f"\n" + "-" * 65)
    print(f"[Sample {idx:02d}] {fn[:30]}...")
    print(f"GT Quê quán  : {gt.get('place_of_origin')}")
    print(f"GT Thường trú: {gt.get('residence')}")
    print(f"Số dòng tìm thấy: {len(lines)}")

    # Tạo ảnh vẽ debug
    vis_img = norm_img.copy()
    cv2.rectangle(vis_img, (x1, y1), (x2, y2), (255, 0, 0), 1)

    res_line1_idx = -1
    for i, line in enumerate(lines):
        line_y = sum(b["ymid"] for b in line) / len(line)
        line_str = " ".join(b["text"] for b in line)
        matched_kw = []
        is_match = False
        if line_y >= 0.78:
            m = _RE_LA_RES_START.search(line_str)
            if m:
                matched_kw.append(m.group(0))
                if res_line1_idx == -1:
                    res_line1_idx = i
                    is_match = True

        status = f"--> RES_START (Matched: {matched_kw})" if is_match else ""
        print(f"  Line {i:02d} (y={line_y:.3f}): '{line_str}' {status}")

    if res_line1_idx == -1:
        for i, line in enumerate(lines):
            line_y = sum(b["ymid"] for b in line) / len(line)
            if line_y >= 0.83:
                res_line1_idx = i
                print(f"  Fallback RES_START at Line {i:02d} (y >= 0.83)")
                break

    # Vẽ bounding box lên vis_img
    for i, line in enumerate(lines):
        line_y = sum(b["ymid"] for b in line) / len(line)
        # Xác định nhóm màu
        if line_y < 0.65:
            color = (0, 255, 0)  # Xanh lá: Họ tên / Ngày sinh
        elif res_line1_idx != -1 and i < res_line1_idx:
            color = (0, 255, 255)  # Vàng: Quê quán
        else:
            color = (255, 0, 255)  # Tím: Thường trú

        for b in line:
            bx1, by1 = int(b["xmin"] * w), int(b["ymin"] * h)
            bx2, by2 = int(b["xmax"] * w), int(b["ymax"] * h)
            cv2.rectangle(vis_img, (bx1, by1), (bx2, by2), color, 2)
            cv2.putText(vis_img, f"L{i}:{b['text'][:8]}", (bx1, max(by1 - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    # Vẽ đường ranh giới Quê quán vs Thường trú
    if res_line1_idx != -1 and res_line1_idx < len(lines):
        boundary_y = int(lines[res_line1_idx][0]["ymin"] * h)
        cv2.line(vis_img, (x1, boundary_y), (x2, boundary_y), (0, 0, 255), 2)
        cv2.putText(vis_img, f"BOUNDARY RES_START L{res_line1_idx}", (x1 + 10, boundary_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    debug_out_path = debug_dir / f"sample_{idx:02d}_debug.png"
    cv2.imwrite(str(debug_out_path), vis_img)
    print(f"  -> Đã lưu ảnh debug: {debug_out_path}")

print("\nHoàn tất xuất ảnh debug chẩn đoán.")
