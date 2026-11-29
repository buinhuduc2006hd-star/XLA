"""Adaptive OCR Extractor với Field-Level Fallback & Metrics (Giai đoạn 3.2 - Pipeline E).

Các thành phần chính:
1. Field Validators: Kiểm tra tính hợp lệ về định dạng/nội dung của từng trường.
2. Field-Level Fallback: Tự động fallback có kiểm soát (tối đa 1 lần retry/trường)
   khi trường trích xuất ban đầu bị thiếu hoặc không đạt chuẩn validation.
3. Metric Evaluators: Tính toán Exact Match, Field Extraction Rate,
   Field Validation Rate, CER (Character Error Rate), WER (Word Error Rate),
   và Document-Level Accuracy.
"""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

from services.calibrated_rois import (
    RECTIFIED_CCCD_ROIS,
    RECTIFIED_GPLX_ROIS,
    extract_calibrated_cccd_fields,
    extract_calibrated_gplx_fields,
    extract_calibrated_cccd_fields_with_raw,
    extract_calibrated_gplx_fields_with_raw,
    extract_calibrated_gplx_fields_with_metadata,
    _crop_region,
    _normalize_width,
    _preprocess_dot_matrix,
    _preprocess_green_channel,
    _ocr_region_smart,
    _extract_gplx_license_from_text,
    _parse_date_with_calendar_check,
)
from services.field_cleaner import (
    clean_full_name,
    clean_place_of_origin,
    clean_residence,
    clean_gplx_address,
    has_label_contamination,
)
from services.document_orientation import get_shared_easyocr_reader
from services.cccd_extractor import (
    Box,
    _clean_id_candidate,
    _parse_date_string,
    _tokens,
    DATE_PATTERN,
    extract_id_number as extract_cccd_id_baseline,
    extract_full_name as extract_cccd_name_baseline,
    extract_date_of_birth as extract_cccd_dob_baseline,
    extract_gender as extract_cccd_gender_baseline,
    extract_nationality as extract_cccd_nat_baseline,
    extract_place_of_origin as extract_cccd_origin_baseline,
    extract_residence as extract_cccd_res_baseline,
    extract_expiry_date as extract_cccd_exp_baseline,
)
from services.gplx_extractor import (
    _NUMBER_DIGIT_FIXES,
    VALID_CLASSES,
    _normalize_class,
    extract_license_number as extract_gplx_lic_baseline,
    extract_full_name as extract_gplx_name_baseline,
    extract_date_of_birth as extract_gplx_dob_baseline,
    extract_nationality as extract_gplx_nat_baseline,
    extract_address as extract_gplx_addr_baseline,
    extract_license_class as extract_gplx_class_baseline,
    extract_expiry as extract_gplx_exp_baseline,
)

logger = logging.getLogger(__name__)


# ===========================================================================
# 1. FIELD VALIDATORS (KIỂM TRA CHẤT LƯỢNG ĐẦU RA CỦA TRƯỜNG)
# ===========================================================================

def validate_id_number(val: str | None) -> bool:
    if not val:
        return False
    clean = re.sub(r"\D", "", val)
    if len(clean) != 12:
        return False
    return not has_label_contamination("id_number", val)


def validate_license_number(val: str | None) -> bool:
    """Kiểm tra tính hợp lệ của Số GPLX (đúng 12 hoặc 9 chữ số, không chứa chữ cái)."""
    if not val:
        return False
    val_clean = val.strip()
    if any(c.isalpha() for c in val_clean):
        return False
    clean = re.sub(r"\D", "", val_clean)
    if len(clean) not in (9, 12):
        return False
    return True


def validate_full_name(val: str | None) -> bool:
    """Kiểm tra tính hợp lệ của trường Họ và tên.

    Yêu cầu:
    - Không rỗng, độ dài tối thiểu 3 ký tự.
    - Không chứa chữ số.
    - Có ít nhất 2 từ.
    - Tuyệt đối không chứa nhãn song ngữ hoặc biến thể nhãn lỗi (LEN / NAMNE...).
    """
    if not val:
        return False
    val_clean = val.strip()
    if len(val_clean) < 3 or any(ch.isdigit() for ch in val_clean):
        return False
    words = val_clean.split()
    if len(words) < 2:
        return False
    if has_label_contamination("full_name", val_clean):
        return False
    return True


def validate_place_of_origin(val: str | None) -> bool:
    """Kiểm tra tính hợp lệ của Quê quán: độ dài >= 5 và không còn nhãn song ngữ."""
    if not val:
        return False
    val_clean = val.strip()
    if len(val_clean) < 5:
        return False
    if has_label_contamination("place_of_origin", val_clean):
        return False
    return True


def validate_residence(val: str | None) -> bool:
    """Kiểm tra tính hợp lệ của Nơi thường trú: độ dài >= 5 và không còn nhãn song ngữ."""
    if not val:
        return False
    val_clean = val.strip()
    if len(val_clean) < 5:
        return False
    if has_label_contamination("residence", val_clean):
        return False
    return True


def validate_address(val: str | None) -> bool:
    """Kiểm tra tính hợp lệ của Địa chỉ GPLX: độ dài >= 5 và không còn nhãn song ngữ."""
    if not val:
        return False
    val_clean = val.strip()
    if len(val_clean) < 5:
        return False
    if has_label_contamination("address", val_clean):
        return False
    return True


def validate_date(val: str | None) -> bool:
    """Kiểm tra ngày tháng hợp lệ trên lịch (1900-2025) và không nhiễm bẩn nhãn/từ bleed."""
    if not val:
        return False
    if has_label_contamination("date_of_birth", val):
        return False
    if re.search(r"\b(?:VI[EỆÊ\w]*\s*NAM|VIETNAM|Quốc\s*tịch|Nationality)\b", val, re.IGNORECASE):
        return False
    return _parse_date_with_calendar_check(val) is not None


def validate_gender(val: str | None) -> bool:
    if not val:
        return False
    return val.strip().lower() in {"nam", "nữ", "nu"}


def validate_nationality(val: str | None) -> bool:
    if not val:
        return False
    val_lower = val.lower()
    toks = _tokens(val)
    return (
        "viet" in toks
        or "nam" in toks
        or any(t.startswith("viet") for t in toks)
        or "vietnam" in val_lower
        or "việt" in val_lower
        or "nam" in val_lower
    )


def validate_license_class(val: str | None) -> bool:
    if not val:
        return False
    return _normalize_class(val) in VALID_CLASSES


def validate_expiry(val: str | None) -> bool:
    if not val:
        return False
    val_lower = val.lower()
    if "không thời hạn" in val_lower or "khong thoi han" in val_lower or "khong" in val_lower:
        return True
    return validate_date(val)


CCCD_VALIDATORS: dict[str, Callable[[str | None], bool]] = {
    "id_number": validate_id_number,
    "full_name": validate_full_name,
    "date_of_birth": validate_date,
    "gender": validate_gender,
    "nationality": validate_nationality,
    "place_of_origin": validate_place_of_origin,
    "residence": validate_residence,
    "expiry_date": validate_expiry,
}

GPLX_VALIDATORS: dict[str, Callable[[str | None], bool]] = {
    "license_number": validate_license_number,
    "full_name": validate_full_name,
    "date_of_birth": validate_date,
    "nationality": validate_nationality,
    "address": validate_address,
    "license_class": validate_license_class,
    "expiry": validate_expiry,
}


# ===========================================================================
# 2. CER & WER EVALUATION METRICS (LEVENSHTEIN DISTANCE)
# ===========================================================================

def levenshtein_distance(s1: str, s2: str) -> int:
    """Khoảng cách Levenshtein giữa 2 chuỗi (ký tự hoặc từ)."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def compute_cer(prediction: str | None, reference: str | None) -> float:
    """Character Error Rate: EditDistance(pred, ref) / max(len(ref), 1)."""
    if reference is None:
        return 0.0 if prediction is None else 1.0
    ref_norm = " ".join(reference.strip().split())
    if prediction is None:
        return 1.0
    pred_norm = " ".join(prediction.strip().split())
    if not ref_norm:
        return 0.0 if not pred_norm else 1.0

    dist = levenshtein_distance(pred_norm, ref_norm)
    return round(dist / len(ref_norm), 4)


def compute_wer(prediction: str | None, reference: str | None) -> float:
    """Word Error Rate: WordEditDistance(pred_words, ref_words) / max(len(ref_words), 1)."""
    if reference is None:
        return 0.0 if prediction is None else 1.0
    ref_words = reference.strip().split()
    if prediction is None:
        return 1.0
    pred_words = prediction.strip().split()
    if not ref_words:
        return 0.0 if not pred_words else 1.0

    # Dùng thuật toán Levenshtein trên danh sách từ
    m, n = len(pred_words), len(ref_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if pred_words[i - 1].lower() == ref_words[j - 1].lower() else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    return round(dp[m][n] / len(ref_words), 4)


def is_exact_match(prediction: str | None, reference: str | None) -> bool:
    """So khớp chính xác sau khi chuẩn hóa khoảng trắng và hạ chữ thường nếu cần."""
    if prediction is None or reference is None:
        return prediction == reference
    p_norm = " ".join(prediction.strip().upper().split())
    r_norm = " ".join(reference.strip().upper().split())
    return p_norm == r_norm


# ===========================================================================
# 3. PIPELINE E: ADAPTIVE OCR EXTRACTOR VỚI FIELD-LEVEL FALLBACK
# ===========================================================================

@dataclass
class ExtractionResult:
    fields: dict[str, str | None]
    valid_flags: dict[str, bool]
    fallback_used: dict[str, bool]
    fallback_sources: dict[str, str | None]
    raw_fields: dict[str, str | None] = field(default_factory=dict)
    clean_flags: dict[str, bool] = field(default_factory=dict)
    needs_review_flags: dict[str, bool] = field(default_factory=dict)
    total_fallbacks: int = 0
    successful_fallbacks: int = 0


def _extract_single_baseline_field(
    yolo_crop: np.ndarray,
    card_type: str,
    field_name: str,
) -> str | None:
    """Trích xuất một trường đơn lẻ từ YOLO crop bằng baseline extractor."""
    norm = _normalize_width(yolo_crop)
    if card_type == "cccd":
        extractors = {
            "id_number": extract_cccd_id_baseline,
            "full_name": extract_cccd_name_baseline,
            "date_of_birth": extract_cccd_dob_baseline,
            "gender": extract_cccd_gender_baseline,
            "nationality": extract_cccd_nat_baseline,
            "place_of_origin": extract_cccd_origin_baseline,
            "residence": extract_cccd_res_baseline,
            "expiry_date": extract_cccd_exp_baseline,
        }
    else:
        extractors = {
            "license_number": extract_gplx_lic_baseline,
            "full_name": extract_gplx_name_baseline,
            "date_of_birth": extract_gplx_dob_baseline,
            "nationality": extract_gplx_nat_baseline,
            "address": extract_gplx_addr_baseline,
            "license_class": extract_gplx_class_baseline,
            "expiry": extract_gplx_exp_baseline,
        }
    func = extractors.get(field_name)
    if func:
        try:
            return func(norm)
        except Exception as e:
            logger.debug(f"Baseline extraction for {field_name} failed: {type(e).__name__}")
            return None
    return None


# Tọa độ điều chỉnh / mở rộng margin cho bước Pose-Rectified OCR Fallback trên ảnh nắn phẳng (856x540)
POSE_FALLBACK_ROIS_CCCD: dict[str, Box] = {
    "id_number": (0.35, 0.34, 0.90, 0.53),
    "full_name": (0.25, 0.50, 0.80, 0.62),
    "date_of_birth": (0.50, 0.58, 0.90, 0.72),
    "place_of_origin": (0.25, 0.70, 0.96, 0.86),
    "residence": (0.25, 0.80, 0.98, 0.99),
    "expiry_date": (0.01, 0.72, 0.40, 0.96),
}

POSE_FALLBACK_ROIS_GPLX: dict[str, Box] = {
    "license_number": (0.46, 0.28, 0.89, 0.36),
    "full_name": (0.46, 0.30, 0.92, 0.42),
    "date_of_birth": (0.58, 0.40, 0.86, 0.50),
    "address": (0.36, 0.540, 0.95, 0.675),
    "license_class": (0.08, 0.78, 0.32, 0.92),  # Mở rộng bao trọn dòng Hạng / Class A1..FE
    "expiry": (0.18, 0.86, 0.65, 0.98),         # Mở rộng bao trọn dòng Ngày hết hạn / Không thời hạn
}


def _extract_single_pose_fallback_field(
    rectified_image: np.ndarray,
    card_type: str,
    field_name: str,
) -> str | None:
    """Trích xuất trường bị thiếu/lỗi bằng Pose-Rectified Fallback trên ảnh đã nắn phẳng 856x540."""
    norm = _normalize_width(rectified_image)
    reader = get_shared_easyocr_reader()

    if card_type == "gplx":
        if field_name == "license_class":
            box = POSE_FALLBACK_ROIS_GPLX["license_class"]
            crop = _crop_region(norm, field_name, box)
            # 1. OCR trực tiếp trên crop mở rộng
            try:
                results = reader.readtext(crop)
                for _, text, _ in results:
                    c = _normalize_class(text)
                    if c:
                        return c
            except Exception as e:
                logger.debug(f"Direct crop OCR fallback for license_class failed: {e}")

            # 2. Tiền xử lý dot-matrix
            try:
                prepped = _preprocess_dot_matrix(crop)
                results_prep = reader.readtext(prepped)
                for _, text, _ in results_prep:
                    c = _normalize_class(text)
                    if c:
                        return c
            except Exception as e:
                logger.debug(f"Preprocessed crop OCR fallback for license_class failed: {e}")

            # 3. Baseline extractor trên toàn ảnh norm
            return extract_gplx_class_baseline(norm)

        elif field_name == "expiry":
            box = POSE_FALLBACK_ROIS_GPLX["expiry"]
            crop = _crop_region(norm, field_name, box)
            try:
                results = reader.readtext(crop)
                joined = " ".join(t for _, t, _ in results)
                tokens = _tokens(joined)
                if tokens & {"khong", "thoi", "han"}:
                    return "Không thời hạn"
                m = DATE_PATTERN.search(joined)
                if m:
                    return f"{m.group(1)}/{m.group(2)}/{m.group(3)}"
                parsed = _parse_date_string(joined)
                if parsed:
                    return parsed
            except Exception as e:
                logger.debug(f"Crop OCR fallback for expiry failed: {e}")

            return extract_gplx_exp_baseline(norm)

        elif field_name == "license_number":
            box = POSE_FALLBACK_ROIS_GPLX.get("license_number")
            if box:
                try:
                    crop = _crop_region(norm, field_name, box)
                    prepped = _preprocess_green_channel(crop)
                    results = reader.readtext(prepped)
                    text = " ".join(t for _, t, _ in results)
                    lic = _extract_gplx_license_from_text(text)
                    if lic:
                        return lic
                except Exception as e:
                    logger.debug(f"Crop OCR fallback for license_number failed: {e}")
            return extract_gplx_lic_baseline(norm)

        elif field_name == "date_of_birth":
            box = POSE_FALLBACK_ROIS_GPLX.get("date_of_birth")
            if box:
                try:
                    crop = _crop_region(norm, field_name, box)
                    results = reader.readtext(crop)
                    text = " ".join(t for _, t, _ in results)
                    dob = _parse_date_with_calendar_check(text)
                    if dob:
                        return dob
                except Exception as e:
                    logger.debug(f"Crop OCR fallback for date_of_birth failed: {e}")
            return None

        else:
            box = POSE_FALLBACK_ROIS_GPLX.get(field_name)
            if box:
                try:
                    crop = _crop_region(norm, field_name, box)
                    results = reader.readtext(crop)
                    if results:
                        return " ".join(t for _, t, _ in results)
                except Exception as e:
                    logger.debug(f"Crop OCR fallback for {field_name} failed: {e}")
            return _extract_single_baseline_field(norm, "gplx", field_name)

    elif card_type == "cccd":
        box = POSE_FALLBACK_ROIS_CCCD.get(field_name)
        if box:
            try:
                crop = _crop_region(norm, field_name, box)
                results = reader.readtext(crop)
                if results:
                    raw_text = " ".join(t for _, t, _ in results)
                    if field_name == "id_number":
                        c = _clean_id_candidate(raw_text)
                        if c and len(c) == 12:
                            return c
                    elif field_name == "date_of_birth":
                        m = DATE_PATTERN.search(raw_text)
                        if m:
                            return f"{m.group(1)}/{m.group(2)}/{m.group(3)}"
                        parsed = _parse_date_string(raw_text)
                        if parsed:
                            return parsed
                    elif field_name == "expiry_date":
                        m = DATE_PATTERN.search(raw_text)
                        if m:
                            return f"{m.group(1)}/{m.group(2)}/{m.group(3)}"
                        parsed = _parse_date_string(raw_text)
                        if parsed:
                            return parsed
                    return raw_text
            except Exception as e:
                logger.debug(f"Crop OCR fallback for CCCD {field_name} failed: {e}")
        return _extract_single_baseline_field(norm, "cccd", field_name)

    return None


def extract_adaptive_pipeline_e(
    rectified_image: np.ndarray,
    yolo_crop: np.ndarray,
    card_type: str,
    mode: str = "accurate",
    max_fallbacks_per_doc: int = 3,
    max_fallback_time_sec: float = 60.0,
) -> ExtractionResult:
    """Pipeline E: Calibrated ROIs + Smart Early-Exit + Field-Level Fallback.

    Args:
        rectified_image: Ảnh đã nắn phẳng (856x540 hoặc crop).
        yolo_crop: Ảnh crop gốc từ YOLO bounding box.
        card_type: 'cccd' hoặc 'gplx'.
        mode: 'fast' (1 pass, không retry/fallback) hoặc 'accurate' (adaptive prep, bounded retry).
        max_fallbacks_per_doc: Ngân sách số lần fallback tối đa cho một tài liệu (ngăn ngừa runaway latency).
        max_fallback_time_sec: Thời gian tối đa dành cho fallback trước khi ngắt an toàn.
    """
    t_start = time.perf_counter()
    is_fast = (str(mode).lower() == "fast")

    # Bước 1: Trích xuất chính trên ảnh Rectified bằng Calibrated ROIs (lấy cả trường sạch và chuỗi thô)
    needs_review_flags: dict[str, bool] = {}
    if card_type == "cccd":
        initial_fields, initial_raw_fields = extract_calibrated_cccd_fields_with_raw(rectified_image, fast_mode=is_fast)
        validators = CCCD_VALIDATORS
    else:
        gplx_res = extract_calibrated_gplx_fields_with_metadata(rectified_image, fast_mode=is_fast)
        if len(gplx_res) == 3:
            initial_fields, initial_raw_fields, gplx_review = gplx_res
            needs_review_flags = dict(gplx_review)
        else:
            initial_fields, initial_raw_fields = gplx_res[0], gplx_res[1]
            needs_review_flags = {}
        validators = GPLX_VALIDATORS

    final_fields = dict(initial_fields)
    final_raw_fields = dict(initial_raw_fields)
    valid_flags: dict[str, bool] = {}
    clean_flags: dict[str, bool] = {}
    fallback_used: dict[str, bool] = {}
    fallback_sources: dict[str, str | None] = {}

    total_fallbacks = 0
    successful_fallbacks = 0

    # Bước 2: Duyệt từng trường để kiểm tra validation và kích hoạt Fallback nếu cần
    for fld, val in initial_fields.items():
        validator = validators.get(fld, lambda v: v is not None)
        is_valid = validator(val)

        if is_valid:
            valid_flags[fld] = True
            fallback_used[fld] = False
            fallback_sources[fld] = "rectified"
        else:
            if is_fast:
                # Fast mode: không thử lại, ưu tiên latency tối đa
                valid_flags[fld] = False
                fallback_used[fld] = False
                fallback_sources[fld] = "rectified" if val else "unextracted"
            else:
                # Accurate mode: Kiểm tra ngân sách xử lý (Bounded Retry & Latency Guard)
                elapsed_sec = time.perf_counter() - t_start
                if total_fallbacks >= max_fallbacks_per_doc or elapsed_sec >= max_fallback_time_sec:
                    logger.warning(
                        f"Fallback budget exceeded (used={total_fallbacks}/{max_fallbacks_per_doc}, "
                        f"elapsed={elapsed_sec:.1f}s/{max_fallback_time_sec}s). "
                        f"Skipping fallback for field '{fld}' to prevent latency runaway."
                    )
                    valid_flags[fld] = False
                    fallback_used[fld] = False
                    fallback_sources[fld] = "rectified" if val else "unextracted"
                    continue

                total_fallbacks += 1
                fallback_used[fld] = True
                logger.debug(f"Triggering field fallback for '{fld}' (initial_valid=False, has_value={bool(val)})")

                # Fallback: Trích xuất có kiểm soát (tối đa 1 lần retry/trường)
                # Nếu có yolo_crop: dùng legacy YOLO crop baseline
                # Nếu yolo_crop là None (Pose-only pipeline): kích hoạt Pose-Rectified OCR Fallback trên rectified_image
                if yolo_crop is not None:
                    recovered_val = _extract_single_baseline_field(yolo_crop, card_type, fld)
                    source_tag = "yolo_crop_baseline"
                else:
                    logger.debug(f"Triggering Pose-Rectified OCR fallback for '{fld}' on rectified image")
                    recovered_val = _extract_single_pose_fallback_field(rectified_image, card_type, fld)
                    source_tag = "pose_rectified_fallback"

                # Làm sạch giá trị fallback nếu cần
                cleaned_recovered = recovered_val
                if fld == "full_name":
                    cleaned_recovered, _, _ = clean_full_name(recovered_val)
                elif fld == "place_of_origin":
                    cleaned_recovered, _, _ = clean_place_of_origin(recovered_val)
                elif fld == "residence":
                    cleaned_recovered, _, _ = clean_residence(recovered_val)
                elif fld == "address":
                    cleaned_recovered, _, _ = clean_gplx_address(recovered_val)
                elif fld == "license_class" and recovered_val:
                    cleaned_recovered = _normalize_class(recovered_val)

                if validator(cleaned_recovered):
                    final_fields[fld] = cleaned_recovered
                    if not final_raw_fields.get(fld):
                        final_raw_fields[fld] = recovered_val
                    valid_flags[fld] = True
                    fallback_sources[fld] = source_tag
                    successful_fallbacks += 1
                    logger.debug(f"Field fallback SUCCEEDED for '{fld}' via {source_tag}")
                else:
                    # Nếu fallback không đạt validator, giữ giá trị ban đầu sạch hơn
                    # Chỉ gán cleaned_recovered nếu ban đầu val rỗng và cleaned_recovered không nhiễm nhãn
                    if not val and cleaned_recovered and not has_label_contamination(fld, cleaned_recovered):
                        final_fields[fld] = cleaned_recovered
                    else:
                        final_fields[fld] = val
                    valid_flags[fld] = False
                    fallback_sources[fld] = "failed"
                    needs_review_flags[fld] = True

    # Bước 3: Đảm bảo làm sạch toàn bộ final_fields và xác định tính sạch (clean)
    if "place_of_origin" in final_fields and final_fields["place_of_origin"]:
        cleaned_orig, _, _ = clean_place_of_origin(final_fields["place_of_origin"])
        if cleaned_orig:
            final_fields["place_of_origin"] = cleaned_orig
    if "residence" in final_fields and final_fields["residence"]:
        cleaned_res, _, _ = clean_residence(final_fields["residence"])
        if cleaned_res:
            final_fields["residence"] = cleaned_res
    if "address" in final_fields and final_fields["address"]:
        cleaned_addr, _, _ = clean_gplx_address(final_fields["address"])
        if cleaned_addr:
            final_fields["address"] = cleaned_addr

    for fld, val in final_fields.items():
        is_clean = not has_label_contamination(fld, val)
        clean_flags[fld] = is_clean
        if not is_clean:
            valid_flags[fld] = False
            needs_review_flags[fld] = True

    return ExtractionResult(
        fields=final_fields,
        valid_flags=valid_flags,
        fallback_used=fallback_used,
        fallback_sources=fallback_sources,
        raw_fields=final_raw_fields,
        clean_flags=clean_flags,
        needs_review_flags=needs_review_flags,
        total_fallbacks=total_fallbacks,
        successful_fallbacks=successful_fallbacks,
    )
