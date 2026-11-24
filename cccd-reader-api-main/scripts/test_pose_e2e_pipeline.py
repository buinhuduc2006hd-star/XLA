"""Kịch bản kiểm thử End-to-End Pose-only Pipeline với Checkpoint YOLOv8-Pose thực tế.

Kiểm tra:
1. Phát hiện 4 keypoints vật lý (TL, TR, BR, BL) từ checkpoint `models/document_pose/best.pt`.
2. Kiểm tra tính hợp lệ hình học (Keypoint Validation).
3. Rectification nắn phẳng trực tiếp về kích thước chuẩn 856x540.
4. Chạy toàn bộ pipeline End-to-End (Pose -> Rectify -> Orientation -> OCR -> Validation).
5. Đo lường latency breakdown trên cả 2 loại thẻ (CCCD, GPLX) và 2 modes (fast, accurate).
6. Bảo mật PII: Không ghi dữ liệu định danh cá nhân ra log.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

# Đảm bảo import từ cccd-reader-api-main
API_ROOT = Path(__file__).resolve().parent.parent
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

import cv2
import numpy as np

from services.document_pose_detector import (
    DocumentPoseDetector,
    ROBOFLOW_KEYPOINT_NAMES,
    validate_card_keypoints,
)
from services.document_rectifier import DocumentRectifier
from services.pipeline_pose import process_document_pose

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("test_pose_e2e")

DEBUG_DIR = API_ROOT / "debug_output" / "pose_e2e_verification"


def find_test_sample(card_type: str) -> Path | None:
    test_dir = API_ROOT / "datasets" / "document_pose" / "images" / "test"
    if not test_dir.exists():
        logger.error(f"Thư mục test không tồn tại: {test_dir}")
        return None
    candidates = list(test_dir.glob(f"{card_type}_*.*"))
    return candidates[0] if candidates else None


def run_keypoint_and_rectification_test(detector: DocumentPoseDetector, rectifier: DocumentRectifier):
    logger.info("=== BẮT ĐẦU KIỂM THỬ 4 KEYPOINTS & RECTIFICATION (PHASE 3) ===")
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    results_summary = {}

    for card_type in ["cccd", "gplx"]:
        img_path = find_test_sample(card_type)
        if not img_path:
            logger.warning(f"Không tìm thấy ảnh test mẫu cho {card_type}")
            continue

        img = cv2.imread(str(img_path))
        assert img is not None, f"Không thể đọc ảnh: {img_path}"
        h, w = img.shape[:2]
        logger.info(f"Đang kiểm tra {card_type.upper()}: {img_path.name} ({w}x{h})")

        # 1. Pose detection
        t0 = time.perf_counter()
        det_res = detector.detect(img, expected_type=card_type)
        pose_time_ms = (time.perf_counter() - t0) * 1000.0

        assert det_res.success, f"Pose detection thất bại trên {card_type}: {det_res.failure_reason}"
        assert det_res.corners is not None and det_res.corners.shape == (4, 2), f"Corners shape không phải (4, 2)"
        assert det_res.document_type == card_type, f"Kỳ vọng {card_type}, nhận {det_res.document_type}"

        # 2. Keypoint validation
        valid, val_err = validate_card_keypoints(det_res.corners, (h, w), det_res.keypoint_confidences)
        assert valid, f"Keypoint validation không qua: {val_err}"

        # 3. Rectification
        t1 = time.perf_counter()
        rect_res = rectifier.rectify_from_corners(img, det_res.corners, card_type=card_type, target_size=(856, 540))
        rect_time_ms = (time.perf_counter() - t1) * 1000.0

        assert rect_res.success, f"Rectification thất bại: {rect_res.error}"
        assert rect_res.rectified_image.shape == (540, 856, 3), f"Sai kích thước rectified: {rect_res.rectified_image.shape}"

        # 4. Lưu ảnh debug trực quan
        debug_vis = img.copy()
        for idx, (pt, name) in enumerate(zip(det_res.corners, ROBOFLOW_KEYPOINT_NAMES)):
            px, py = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(debug_vis, (px, py), 6, (0, 255, 0), -1)
            cv2.putText(debug_vis, f"{idx}:{name}", (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        poly = det_res.corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(debug_vis, [poly], isClosed=True, color=(255, 0, 0), thickness=2)

        cv2.imwrite(str(DEBUG_DIR / f"{card_type}_keypoints_detected.jpg"), debug_vis)
        cv2.imwrite(str(DEBUG_DIR / f"{card_type}_rectified_856x540.jpg"), rect_res.rectified_image)

        corners_formatted = [
            {"index": i, "name": ROBOFLOW_KEYPOINT_NAMES[i], "x": float(round(pt[0], 1)), "y": float(round(pt[1], 1)), "conf": float(round(det_res.keypoint_confidences[i], 3))}
            for i, pt in enumerate(det_res.corners)
        ]

        results_summary[card_type] = {
            "image": img_path.name,
            "dimensions": f"{w}x{h}",
            "confidence": round(det_res.confidence, 4),
            "pose_ms": round(pose_time_ms, 2),
            "rect_ms": round(rect_time_ms, 2),
            "corners": corners_formatted,
            "rectified_shape": list(rect_res.rectified_image.shape),
        }
        logger.info(f"-> {card_type.upper()} PASS: Pose {pose_time_ms:.1f}ms, Rectify {rect_time_ms:.1f}ms, Conf {det_res.confidence:.3f}")

    return results_summary


def run_e2e_pipeline_test():
    logger.info("=== BẮT ĐẦU KIỂM THỬ END-TO-END OCR PIPELINE (PHASE 4) ===")
    pipeline_benchmarks = []

    for card_type in ["cccd", "gplx"]:
        img_path = find_test_sample(card_type)
        if not img_path:
            continue

        img = cv2.imread(str(img_path))
        for mode in ["fast", "accurate"]:
            logger.info(f"Đang chạy End-to-End: Type={card_type.upper()}, Mode={mode}...")
            resp = process_document_pose(image=img, mode=mode, document_type=card_type)

            assert resp.success, f"Pipeline thất bại trên {card_type} ({mode})"
            assert resp.pipeline_mode == "pose", f"Pipeline mode không phải 'pose': {resp.pipeline_mode}"
            assert resp.processing.rectification_success, "Rectification không thành công trong pipeline"
            assert resp.keypoints is not None and len(resp.keypoints) == 4, "Keypoints không đủ 4 điểm"

            extracted_fields = {k: ("<EXISTS>" if v.value else "<EMPTY>") for k, v in resp.fields.items()}
            num_extracted = sum(1 for v in resp.fields.values() if v.value)
            num_valid = sum(1 for v in resp.fields.values() if v.valid)
            fallback_sources_summary = {k: v.source for k, v in resp.fields.items()}

            bench = {
                "card_type": card_type,
                "mode": mode,
                "num_fields": len(resp.fields),
                "extracted_fields_count": num_extracted,
                "valid_fields_count": num_valid,
                "sources": fallback_sources_summary,
                "timing_ms": resp.timing_ms.model_dump() if hasattr(resp.timing_ms, "model_dump") else resp.timing_ms.dict(),
                "orientation_degrees": resp.processing.orientation_degrees,
                "rectification_method": resp.processing.rectification_method,
            }
            pipeline_benchmarks.append(bench)
            t = resp.timing_ms
            logger.info(f"-> {card_type.upper()} [{mode}] SUCCESS: Total={t.total_ms:.1f}ms (Pose={t.detection_ms:.1f}ms, Rect={t.rectification_ms:.1f}ms, Orient={t.orientation_ms:.1f}ms, OCR={t.ocr_ms:.1f}ms) | Extracted {num_extracted}/{len(resp.fields)} | Valid {num_valid}/{len(resp.fields)}")

    return pipeline_benchmarks


def main():
    detector = DocumentPoseDetector()
    rectifier = DocumentRectifier()

    p3_results = run_keypoint_and_rectification_test(detector, rectifier)
    p4_results = run_e2e_pipeline_test()

    report = {
        "phase3_keypoint_and_rectification": p3_results,
        "phase4_e2e_pipeline_benchmarks": p4_results,
    }

    report_path = DEBUG_DIR / "pose_e2e_benchmark_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(f"Đã lưu báo cáo kiểm thử E2E: {report_path}")
    print("\n" + "=" * 80)
    print("HOÀN THÀNH KIỂM THỬ E2E POSE PIPELINE (PHASE 7 OCR FALLBACK)")
    print("=" * 80)
    for b in p4_results:
        t = b["timing_ms"]
        print(f"[{b['card_type'].upper():4s}] {b['mode']:8s} | Fields: {b['extracted_fields_count']}/{b['num_fields']} (Valid: {b['valid_fields_count']}) | Pose: {t['detection_ms']:6.1f}ms | Rect: {t['rectification_ms']:5.1f}ms | Orient: {t['orientation_ms']:6.1f}ms | OCR: {t['ocr_ms']:6.1f}ms | Total: {t['total_ms']:7.1f}ms")
        fallback_used = {k: v for k, v in b['sources'].items() if 'fallback' in str(v)}
        if fallback_used:
            print(f"       -> Fallback sources: {fallback_used}")
    print("=" * 80)


if __name__ == "__main__":
    main()
