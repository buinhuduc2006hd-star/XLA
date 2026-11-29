"""Bộ tọa độ ROI hiệu chuẩn chuyên biệt cho ảnh đã qua Rectification (856x540).

Giai đoạn 3.1 & 3.2: ROI Calibration & OCR Accuracy Optimization cho CCCD và GPLX.
- Giữ nguyên bộ ROI gốc trong services/cccd_extractor.py và services/gplx_extractor.py
  để bảo vệ tuyệt đối baseline của Giai đoạn 1.
- Hiệu chuẩn độc lập RECTIFIED_CCCD_ROIS và RECTIFIED_GPLX_ROIS dựa trên số liệu
  đo đạc phân bố thực tế của các khối văn bản trên ảnh chuẩn hóa 856x540 px.
- Khắc phục triệt để:
  + CCCD date_of_birth & full_name regressions.
  + GPLX license_class dot-matrix letter parsing ('Al' -> 'A1').
  + GPLX expiry ("Không thời hạn" & coordinate shift y: 0.74-0.86).
  + GPLX license_number red font recognition.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime
from typing import Callable

import cv2
import numpy as np

from services.cccd_extractor import (
    BOX_PADDING,
    MIN_CONFIDENCE,
    Box,
    OcrCandidate,
    OcrLine,
    _crop_region,
    _normalize_width,
    _ocr_region,
    _tokens,
    _parse_date_string,
    _clean_id_candidate,
    PREPROCESS_VARIANTS,
    _run_ocr,
)
from services.field_cleaner import (
    clean_full_name,
    clean_place_of_origin,
    clean_residence,
    clean_gplx_address,
    has_label_contamination,
)
from services.gplx_extractor import (
    _CLASS_DIGIT_FIXES,
    _NUMBER_DIGIT_FIXES,
    VALID_CLASSES,
    DATE_PATTERN,
    _normalize_class,
)

logger = logging.getLogger(__name__)

# ===========================================================================
# 1. BẢNG ROI HIỆU CHUẨN CHO THẺ CCCD (GẮN CHIP 2021) TRÊN ẢNH 856x540
# ===========================================================================

# Tọa độ chuẩn hóa (x1, y1, x2, y2) trên không gian ảnh nắn phẳng [0, 1]
RECTIFIED_BOX_CCCD_ID_NUMBER: Box = (0.37, 0.36, 0.88, 0.51)
RECTIFIED_BOX_CCCD_FULL_NAME: Box = (0.28, 0.555, 0.78, 0.640)  # y1 hạ xuống 0.555 tránh nhãn 'Họ và tên / Full name'
RECTIFIED_BOX_CCCD_DATE_OF_BIRTH: Box = (0.52, 0.59, 0.88, 0.71)  # mở rộng x1 sang 0.52
RECTIFIED_BOX_CCCD_GENDER: Box = (0.44, 0.63, 0.62, 0.73)
RECTIFIED_BOX_CCCD_NATIONALITY: Box = (0.78, 0.63, 0.99, 0.74)
RECTIFIED_BOX_CCCD_PLACE_OF_ORIGIN: Box = (0.28, 0.71, 0.94, 0.84)
RECTIFIED_BOX_CCCD_RESIDENCE_LINE_1: Box = (0.50, 0.81, 0.98, 0.90)  # x1 nâng lên 0.50 tránh nhãn 'Place of residence' bên trái
RECTIFIED_BOX_CCCD_RESIDENCE_LINE_2: Box = (0.28, 0.87, 0.96, 0.98)
RECTIFIED_BOX_CCCD_EXPIRY_DATE: Box = (0.06, 0.86, 0.35, 0.96)

RECTIFIED_CCCD_ROIS: dict[str, Box] = {
    "id_number": RECTIFIED_BOX_CCCD_ID_NUMBER,
    "full_name": RECTIFIED_BOX_CCCD_FULL_NAME,
    "date_of_birth": RECTIFIED_BOX_CCCD_DATE_OF_BIRTH,
    "gender": RECTIFIED_BOX_CCCD_GENDER,
    "nationality": RECTIFIED_BOX_CCCD_NATIONALITY,
    "place_of_origin": RECTIFIED_BOX_CCCD_PLACE_OF_ORIGIN,
    "residence_line_1": RECTIFIED_BOX_CCCD_RESIDENCE_LINE_1,
    "residence_line_2": RECTIFIED_BOX_CCCD_RESIDENCE_LINE_2,
    "expiry_date": RECTIFIED_BOX_CCCD_EXPIRY_DATE,
}

# ===========================================================================
# 2. BẢNG ROI HIỆU CHUẨN CHO THẺ GPLX (PET) TRÊN ẢNH 856x540
# ===========================================================================

# Tọa độ đo đạc thực tế chính xác trên ảnh 856x540
RECTIFIED_BOX_GPLX_LICENSE_NUMBER: Box = (0.46, 0.28, 0.89, 0.36)
RECTIFIED_BOX_GPLX_FULL_NAME: Box = (0.48, 0.335, 0.92, 0.420)  # Value-Only Crop: tránh đè dòng Số GPLX và nhãn Full name
RECTIFIED_BOX_GPLX_DATE_OF_BIRTH: Box = (0.58, 0.40, 0.86, 0.50)
RECTIFIED_BOX_GPLX_NATIONALITY: Box = (0.60, 0.47, 0.86, 0.56)
RECTIFIED_BOX_GPLX_ADDRESS: Box = (0.36, 0.540, 0.95, 0.675)  # Mở rộng y1=0.540, y2=0.675 bao trọn địa chỉ kể cả khi trượt Y
RECTIFIED_BOX_GPLX_CLASS: Box = (0.08, 0.78, 0.32, 0.92)  # Chuẩn hóa vùng Hạng bằng A1..FE
RECTIFIED_BOX_GPLX_EXPIRES: Box = (0.18, 0.86, 0.65, 0.98)  # Chuẩn hóa vùng Ngày hết hạn / Không thời hạn

RECTIFIED_GPLX_ROIS: dict[str, Box] = {
    "license_number": RECTIFIED_BOX_GPLX_LICENSE_NUMBER,
    "full_name": RECTIFIED_BOX_GPLX_FULL_NAME,
    "date_of_birth": RECTIFIED_BOX_GPLX_DATE_OF_BIRTH,
    "nationality": RECTIFIED_BOX_GPLX_NATIONALITY,
    "address": RECTIFIED_BOX_GPLX_ADDRESS,
    "license_class": RECTIFIED_BOX_GPLX_CLASS,
    "expiry": RECTIFIED_BOX_GPLX_EXPIRES,
}


# ===========================================================================
# TIỀN XỬ LÝ NÂNG CAO CHO CÁC TRƯỜNG ĐẶC THÙ
# ===========================================================================

def _preprocess_green_channel(crop: np.ndarray) -> np.ndarray:
    """Tách kênh Green để tối đa tương phản chữ đỏ (Số GPLX thẻ PET)."""
    if len(crop.shape) == 3:
        green = crop[:, :, 1]
    else:
        green = crop
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(green)
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    return cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)


def _preprocess_dot_matrix(crop: np.ndarray) -> np.ndarray:
    """Tiền xử lý tăng cường cho chữ ma trận chấm / in kim (Hạng GPLX A1/B2)."""
    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)
    # Nhị phân hóa Otsu để tôn nét chữ
    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Morphology đóng nhẹ để nối nét chấm
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    return closed


def _preprocess_gplx_name(crop: np.ndarray) -> np.ndarray:
    """Tiền xử lý tăng cường độ nét cho dòng Họ và tên GPLX: upscale 1.5x và CLAHE nhẹ."""
    h, w = crop.shape[:2]
    upscaled = cv2.resize(crop, (int(w * 1.5), int(h * 1.5)), interpolation=cv2.INTER_CUBIC)
    if len(upscaled.shape) == 3:
        gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    else:
        gray = upscaled
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4))
    return clahe.apply(gray)


def _parse_date_with_calendar_check(text: str | None) -> str | None:
    """Trích xuất và kiểm định ngày tháng bằng lịch thực tế (ngày 1-31, tháng 1-12, năm 1900-2025)."""
    if not text:
        return None
    # Loại bỏ các từ bleed như VIỆT NAM, VIETNAM, Nam, Nữ, Nationality
    t_clean = re.sub(
        r"\b(?:VI[EỆÊ\w]*\s*NAM|VIETNAM|Nationality|Quốc\s*tịch|Date\s*of\s*birth|Ng[aà]y\s*sinh)\b",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()

    # 1. Chuẩn hóa khoảng trắng quanh dấu phân cách
    t_clean = re.sub(r"(\d)\s+[/.\-]\s*(\d)", r"\1/\2", t_clean)
    t_clean = re.sub(r"(\d)\s*[/.\-]\s+(\d)", r"\1/\2", t_clean)

    # 2. Hai dấu phân cách: DD/MM/YYYY (hỗ trợ phân cách OCR lỗi: /, ., -, |, l, 1, :)
    m2 = re.search(r"\b(\d{1,2})[/.\-|:l1](\d{1,2})[/.\-|:l1](\d{4})\b", t_clean)
    if m2:
        d_str, m_str, y_str = m2.groups()
        try:
            d, m, y = int(d_str), int(m_str), int(y_str)
            if 1900 <= y <= 2025 and 1 <= m <= 12 and 1 <= d <= 31:
                dt = datetime(y, m, d)
                return dt.strftime("%d/%m/%Y")
        except ValueError:
            pass

    # 3. Một dấu phân cách khuyết: DD/MMYYYY hoặc DDMM/YYYY
    m1a = re.search(r"\b(\d{2})[/.\-|:l1](\d{2})(\d{4})\b", t_clean)
    if m1a:
        d_str, m_str, y_str = m1a.groups()
        try:
            d, m, y = int(d_str), int(m_str), int(y_str)
            if 1900 <= y <= 2025 and 1 <= m <= 12 and 1 <= d <= 31:
                dt = datetime(y, m, d)
                return dt.strftime("%d/%m/%Y")
        except ValueError:
            pass

    m1b = re.search(r"\b(\d{2})(\d{2})[/.\-|:l1](\d{4})\b", t_clean)
    if m1b:
        d_str, m_str, y_str = m1b.groups()
        try:
            d, m, y = int(d_str), int(m_str), int(y_str)
            if 1900 <= y <= 2025 and 1 <= m <= 12 and 1 <= d <= 31:
                dt = datetime(y, m, d)
                return dt.strftime("%d/%m/%Y")
        except ValueError:
            pass

    # 4. 8 chữ số liền nhau DDMMYYYY
    for m8 in re.finditer(r"\b(\d{2})(\d{2})(\d{4})\b", t_clean):
        d_str, m_str, y_str = m8.groups()
        try:
            d, m, y = int(d_str), int(m_str), int(y_str)
            if 1900 <= y <= 2025 and 1 <= m <= 12 and 1 <= d <= 31:
                dt = datetime(y, m, d)
                return dt.strftime("%d/%m/%Y")
        except ValueError:
            continue

    # 5. Fallback _parse_date_string nếu nằm trong dải năm 1900-2025
    parsed = _parse_date_string(t_clean)
    if parsed:
        parts = parsed.split("/")
        if len(parts) == 3:
            try:
                y = int(parts[2])
                if 1900 <= y <= 2025:
                    return parsed
            except ValueError:
                pass

    return None


def _ocr_region_smart(
    image: np.ndarray,
    field: str,
    box: Box,
    validator: Callable[[str], bool] | None = None,
    min_confidence: float = 0.25,
    custom_preprocessor: Callable[[np.ndarray], np.ndarray] | None = None,
    fast_mode: bool = False,
    return_candidate: bool = False,
) -> list[str] | OcrCandidate:
    """OCR vùng ROI với Early Exit khi kết quả thỏa mãn validator, hỗ trợ profiling và bảo vệ PII."""
    t_start = time.perf_counter()
    crop = _crop_region(image, field, box)
    h_c, w_c = crop.shape[:2]

    variants = list(PREPROCESS_VARIANTS)
    if custom_preprocessor is not None:
        if field == "license_number":
            variants.insert(0, ("custom_smart", custom_preprocessor))
        else:
            variants.append(("custom_smart", custom_preprocessor))

    if field in ("expiry_date", "date_of_birth"):
        # Đối với các vùng ngày tháng cỡ nhỏ trên ảnh nắn phẳng 856x540,
        # _enhance_gray (khử nhiễu NL-Means) làm mờ các nét số mảnh.
        # Ưu tiên ảnh màu gốc (color/_identity) giúp EasyOCR nhận diện chuẩn xác nhất.
        variants = [v for v in variants if v[0] == "color"] + [v for v in variants if v[0] != "color"]

    if fast_mode:
        # Fast mode: chỉ chạy biến thể ưu tiên để tối ưu tốc độ CPU
        variants = [variants[0]]

    best_parts: list[str] = []
    best_candidate: OcrCandidate | None = None
    best_weight: float = -1.0
    ocr_calls = 0
    total_prep_ms = 0.0
    total_ocr_ms = 0.0
    early_exit_used = False

    for name, prep in variants:
        t_p0 = time.perf_counter()
        try:
            prepped = prep(crop)
        except Exception as e:
            logger.debug(f"Preprocess variant {name} failed: {type(e).__name__}")
            continue
        total_prep_ms += (time.perf_counter() - t_p0) * 1000.0

        t_o0 = time.perf_counter()
        try:
            cand = _run_ocr(prepped, field, name, min_confidence=min_confidence)
            ocr_calls += 1
        except Exception as e:
            logger.debug(f"OCR variant {name} failed: {type(e).__name__}")
            continue
        total_ocr_ms += (time.perf_counter() - t_o0) * 1000.0

        if cand.parts:
            # Nếu có validator và bất kỳ phần nào thỏa mãn -> Early Exit ngay lập tức!
            if validator:
                for p in cand.parts:
                    if validator(p):
                        early_exit_used = True
                        logger.debug(f"{field} Early Exit via validator on variant '{name}' (len={len(p)})")
                        best_parts = cand.parts
                        best_candidate = cand
                        break
                if early_exit_used:
                    break

                joined = " ".join(cand.parts)
                if validator(joined):
                    early_exit_used = True
                    logger.debug(f"{field} Early Exit via validator (joined) on variant '{name}' (len={len(joined)})")
                    best_parts = cand.parts
                    best_candidate = cand
                    break

            if fast_mode:
                best_parts = cand.parts
                best_candidate = cand
                break

            if cand.weight > best_weight:
                best_weight = cand.weight
                best_parts = cand.parts
                best_candidate = cand

    total_time_ms = (time.perf_counter() - t_start) * 1000.0
    # Profiling log không chứa bất kỳ nội dung OCR nhạy cảm nào (PII-safe):
    logger.debug(
        f"ROI Profile [{field}]: dims={w_c}x{h_c}, ocr_calls={ocr_calls}, "
        f"prep_ms={total_prep_ms:.1f}, ocr_ms={total_ocr_ms:.1f}, "
        f"early_exit={early_exit_used}, retries={max(0, ocr_calls - 1)}, total_ms={total_time_ms:.1f}"
    )

    if return_candidate:
        return best_candidate or OcrCandidate("none", [], 0.0, 0.0, [])
    return best_parts


# ===========================================================================
# HÀM TRÍCH XUẤT CHO CCCD & GPLX
# ===========================================================================

_RE_LA_NAME_LABEL = re.compile(
    r"\b(?:Họ|tên|Full|name|LEN|NAMNE|Ho\b|va\s*len|Fulnan|Aqawnie|unomo|ame)\b",
    re.IGNORECASE,
)
_RE_LA_DOB_TOKEN = re.compile(
    r"(?:\b\d{2}/\d{2}/\d{4}\b|\b\d{2}/\d{2}/\d{2}\b|\bDate\b|\b0f\b|\bbirth\b|\bbith\b|\bbirh\b|\b0Duth\b)",
    re.IGNORECASE,
)
_RE_LA_RES_START = re.compile(
    r"\b(?:N[oơ]i\s*th[uư][oờơ\w]*ng\s*tr[uú]|th[uư][oờơ\w]*ng\s*tr[uú]|N[oơ]i\s*c[uư]\s*tr[uú]|"
    r"Nolnuonatp|Nothuonu|Nonhuong|Place\s*o[f/]?\s*residen\w*|Pl[a-z0-9]+\s*[@\w/\\|%fí]+\s*resido\w*|"
    r"Place\s*CfesOerc|Place\s*esicenc|residen\w*|residorico|CfesOerc|0fresidence|olresidence|Ivsunce|"
    r"Th[oôòóõọơớởỡợ]n|Jh[oô]n|S[oố]|T[oổ]|X[oó]m|Khu|[AẤ]p|Ph[oố]|Đ[uư][oờ]ng)\b",
    re.IGNORECASE,
)
_RE_LA_EXPIRY_NOISE = re.compile(
    r"^(?:2091|2031|0322031|031|782031|3/2031|\d{1,4}/\d{4}|\d{4,8}|\d{1,2}/\d{4})$",
    re.IGNORECASE,
)
_RE_LA_EXPIRY_LEADING = re.compile(
    r"^(?:2091|2031|0322031|031|782031|3/2031|\d{1,4}/\d{4}|\d{4,8}|\d{1,2}/\d{4})\s*",
    re.IGNORECASE,
)


def _cluster_boxes_into_lines(boxes: list[dict], y_threshold: float = 0.032) -> list[list[dict]]:
    """Gom cụm các hộp bounding boxes theo trục ngang thành từng dòng văn bản."""
    boxes_sorted = sorted(boxes, key=lambda b: b["ymid"])
    lines: list[list[dict]] = []
    current_line: list[dict] = []
    current_y: float | None = None
    for b in boxes_sorted:
        if current_y is None:
            current_line.append(b)
            current_y = b["ymid"]
        elif abs(b["ymid"] - current_y) < y_threshold:
            current_line.append(b)
            current_y = sum(x["ymid"] for x in current_line) / len(current_line)
        else:
            current_line.sort(key=lambda x: x["xmin"])
            lines.append(current_line)
            current_line = [b]
            current_y = b["ymid"]
    if current_line:
        current_line.sort(key=lambda x: x["xmin"])
        lines.append(current_line)
    return lines


def extract_cccd_layout_aware(
    norm_img: np.ndarray,
    reader: Any | None = None,
) -> tuple[dict[str, str | None], dict[str, str | None]]:
    """Trích xuất 3 trường CCCD (Họ và tên, Quê quán, Nơi thường trú) bằng Layout-Aware OCR.

    Quét toàn bộ khối thông tin bên phải (y: 0.48-0.98, x: 0.24-0.99) trong 1 lần gọi EasyOCR,
    gom cụm các hộp văn bản theo dòng ngang (line clustering) và phân loại ngữ nghĩa theo
    thứ tự cấu trúc chuẩn thẻ CCCD gắn chip (Thông tư 06/2021/TT-BCA).
    """
    h, w = norm_img.shape[:2]
    y1, y2 = int(0.48 * h), int(0.98 * h)
    x1, x2 = int(0.24 * w), int(0.99 * w)
    info_block = norm_img[y1:y2, x1:x2]

    if reader is None:
        from services.ocr_service import reader as default_reader
        reader = default_reader

    try:
        dets = reader.readtext(info_block)
    except Exception as e:
        logger.warning(f"EasyOCR readtext on CCCD info block failed: {e}")
        return {}, {}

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
        })

    # Loại bỏ nhiễu góc dưới bên trái (ngày hết hạn hoặc viền ảnh chân dung)
    boxes_filtered = [
        b for b in boxes
        if not (b["ymid"] > 0.85 and b["xmax"] < 0.35)
        and not (b["ymid"] < 0.52 and b["xmax"] < 0.35)
    ]

    lines = _cluster_boxes_into_lines(boxes_filtered)

    cleaned_res: dict[str, str | None] = {"full_name": None, "place_of_origin": None, "residence": None}
    raw_res: dict[str, str | None] = {"full_name": None, "place_of_origin": None, "residence": None}

    # 1. Họ và tên: dòng nằm giữa y=0.50-0.65 có tỷ lệ chữ hoa >= 50%
    for line in lines:
        line_y = sum(b["ymid"] for b in line) / len(line)
        if 0.50 <= line_y <= 0.65:
            cand_tokens = [
                b["text"] for b in line
                if not _RE_LA_NAME_LABEL.search(b["text"]) and not _RE_LA_DOB_TOKEN.search(b["text"])
            ]
            if cand_tokens:
                cand_str = " ".join(cand_tokens)
                alphas = [c for c in cand_str if c.isalpha()]
                if alphas and (sum(1 for c in alphas if c.isupper()) / len(alphas) >= 0.50):
                    raw_res["full_name"] = cand_str
                    cl_name, _, _ = clean_full_name(cand_str)
                    if cl_name and len(cl_name.split()) >= 2:
                        cleaned_res["full_name"] = cl_name
                        break

    # 2. Điểm bắt đầu Nơi thường trú
    res_line1_idx = -1
    for i, line in enumerate(lines):
        line_y = sum(b["ymid"] for b in line) / len(line)
        if line_y >= 0.78:
            line_str = " ".join(b["text"] for b in line)
            if _RE_LA_RES_START.search(line_str):
                res_line1_idx = i
                break
    if res_line1_idx == -1:
        for i, line in enumerate(lines):
            line_y = sum(b["ymid"] for b in line) / len(line)
            if line_y >= 0.83:
                res_line1_idx = i
                break

    # 3. Quê quán (các dòng giữa y=0.72 và res_line1_idx)
    from services.field_cleaner import _RE_PURE_ORIGIN_LABEL, _RE_ORIGIN_PREFIX
    origin_tokens = []
    if res_line1_idx != -1:
        for i in range(res_line1_idx):
            line = lines[i]
            line_y = sum(b["ymid"] for b in line) / len(line)
            if line_y >= 0.72:
                for b in line:
                    t = b["text"]
                    if _RE_PURE_ORIGIN_LABEL.match(t):
                        continue
                    cleaned_tok = _RE_ORIGIN_PREFIX.sub("", t).strip()
                    if cleaned_tok:
                        origin_tokens.append(cleaned_tok)
    if origin_tokens:
        raw_res["place_of_origin"] = " ".join(origin_tokens)
        cl_orig, _, _ = clean_place_of_origin(raw_res["place_of_origin"])
        cleaned_res["place_of_origin"] = cl_orig

    # 4. Nơi thường trú (các dòng từ res_line1_idx trở xuống)
    from services.field_cleaner import _RE_PURE_RESIDENCE_LABEL, _RE_RESIDENCE_PREFIX
    res_lines_clean = []
    if res_line1_idx != -1:
        for i in range(res_line1_idx, len(lines)):
            line = lines[i]
            line_tokens = []
            for b in line:
                t = b["text"]
                if _RE_LA_EXPIRY_NOISE.match(t):
                    continue
                if _RE_PURE_RESIDENCE_LABEL.match(t):
                    continue
                cleaned_tok = _RE_RESIDENCE_PREFIX.sub("", t).strip()
                cleaned_tok = _RE_LA_EXPIRY_LEADING.sub("", cleaned_tok).strip()
                if cleaned_tok and len(cleaned_tok) >= 2:
                    line_tokens.append(cleaned_tok)
            if line_tokens:
                res_lines_clean.append(" ".join(line_tokens))
    if res_lines_clean:
        raw_res["residence"] = ", ".join(res_lines_clean)
        cl_res, _, _ = clean_residence(raw_res["residence"])
        cleaned_res["residence"] = cl_res

    return cleaned_res, raw_res


def extract_calibrated_cccd_fields_with_raw(
    image: np.ndarray,
    fast_mode: bool = False,
) -> tuple[dict[str, str | None], dict[str, str | None]]:
    """Trích xuất trường CCCD trả về cả trường đã làm sạch và chuỗi OCR thô nguyên bản."""
    norm_image = _normalize_width(image)

    # 1. Số CCCD: 12 chữ số
    def _is_valid_id(val: str) -> bool:
        c = _clean_id_candidate(val)
        return bool(c and len(c) == 12)

    id_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "id_number",
        RECTIFIED_BOX_CCCD_ID_NUMBER,
        validator=_is_valid_id,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_id = " ".join(id_cand.parts) if id_cand.parts else None
    id_number = None
    for part in id_cand.parts:
        c = _clean_id_candidate(part)
        if c:
            id_number = c
            break
    if not id_number and id_cand.parts:
        id_number = _clean_id_candidate("".join(id_cand.parts))

    # 2. Họ và tên: làm sạch các nhãn có thể lẫn và phân tách dòng
    name_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "full_name",
        RECTIFIED_BOX_CCCD_FULL_NAME,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_full_name = " ".join(name_cand.parts) if name_cand.parts else None
    full_name, _, _ = clean_full_name(raw_full_name, lines=name_cand.lines)

    # 3. Ngày sinh
    def _is_valid_date(val: str) -> bool:
        return _parse_date_with_calendar_check(val) is not None

    dob_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "date_of_birth",
        RECTIFIED_BOX_CCCD_DATE_OF_BIRTH,
        validator=_is_valid_date,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_dob = " ".join(dob_cand.parts) if dob_cand.parts else None
    date_of_birth = None
    for p in dob_cand.parts:
        d = _parse_date_with_calendar_check(p)
        if d:
            date_of_birth = d
            break
    if not date_of_birth and dob_cand.parts:
        date_of_birth = _parse_date_with_calendar_check(" ".join(dob_cand.parts))

    # 4. Giới tính
    gender_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "gender",
        RECTIFIED_BOX_CCCD_GENDER,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_gender = " ".join(gender_cand.parts) if gender_cand.parts else None
    gender = None
    for p in gender_cand.parts:
        p_up = p.upper()
        if "NAM" in p_up and "VIET" not in p_up:
            gender = "Nam"
            break
        elif "NU" in p_up or "NỮ" in p_up:
            gender = "Nữ"
            break

    # 5. Quốc tịch
    nat_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "nationality",
        RECTIFIED_BOX_CCCD_NATIONALITY,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_nationality = " ".join(nat_cand.parts) if nat_cand.parts else None
    nationality = "Việt Nam" if any("VIET" in p.upper() or "NAM" in p.upper() for p in nat_cand.parts) else None

    # 6. Quê quán: làm sạch nhãn và hỗ trợ dòng
    orig_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "place_of_origin",
        RECTIFIED_BOX_CCCD_PLACE_OF_ORIGIN,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_place_of_origin = " ".join(orig_cand.parts) if orig_cand.parts else None
    place_of_origin, _, _ = clean_place_of_origin(raw_place_of_origin, lines=orig_cand.lines)

    # 7. Nơi thường trú: ghép các dòng và làm sạch nhãn
    res1_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "residence_line_1",
        RECTIFIED_BOX_CCCD_RESIDENCE_LINE_1,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    res2_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "residence_line_2",
        RECTIFIED_BOX_CCCD_RESIDENCE_LINE_2,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_res_lines = [l for l in [" ".join(res1_cand.parts), " ".join(res2_cand.parts)] if l.strip()]
    raw_residence = ", ".join(raw_res_lines) if raw_res_lines else None
    all_res_lines = list(res1_cand.lines) + list(res2_cand.lines)
    residence, _, _ = clean_residence(raw_residence, lines=all_res_lines)

    # 8. Ngày hết hạn
    exp_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "expiry_date",
        RECTIFIED_BOX_CCCD_EXPIRY_DATE,
        validator=_is_valid_date,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_expiry_date = " ".join(exp_cand.parts) if exp_cand.parts else None
    expiry_date = None
    for p in exp_cand.parts:
        if "KHONG" in p.upper() or "THOI HAN" in p.upper() or "KHÔNG" in p.upper():
            expiry_date = "Không thời hạn"
            break
        d = _parse_date_with_calendar_check(p)
        if d:
            expiry_date = d
            break
    if not expiry_date and exp_cand.parts:
        expiry_date = _parse_date_with_calendar_check(" ".join(exp_cand.parts))

    cleaned = {
        "id_number": id_number,
        "full_name": full_name,
        "date_of_birth": date_of_birth,
        "gender": gender,
        "nationality": nationality,
        "place_of_origin": place_of_origin,
        "residence": residence,
        "expiry_date": expiry_date,
    }
    raw = {
        "id_number": raw_id,
        "full_name": raw_full_name,
        "date_of_birth": raw_dob,
        "gender": raw_gender,
        "nationality": raw_nationality,
        "place_of_origin": raw_place_of_origin,
        "residence": raw_residence,
        "expiry_date": raw_expiry_date,
    }

    # Tối ưu hóa chính xác 3 trường CCCD (Họ và tên, Quê quán, Nơi thường trú)
    # Áp dụng giải thuật Layout-Aware Hybrid: ưu tiên kết quả từ Layout-Aware Semantic Parser,
    # chỉ giữ lại kết quả static ROI nếu Layout-Aware không trả về hoặc không đạt tiêu chuẩn làm sạch.
    try:
        layout_cleaned, layout_raw = extract_cccd_layout_aware(norm_image)

        # 1. Họ và tên: Khắc phục cắt chữ và lẫn nhãn
        if layout_cleaned.get("full_name"):
            fn_cand = layout_cleaned["full_name"]
            if len(fn_cand.split()) >= 2 and not has_label_contamination("full_name", fn_cand):
                cleaned["full_name"] = fn_cand
                raw["full_name"] = layout_raw.get("full_name") or fn_cand

        # 2. Quê quán: Hỗ trợ nhiều dòng và chống bleed giới tính/quốc tịch
        if layout_cleaned.get("place_of_origin"):
            po_cand = layout_cleaned["place_of_origin"]
            if len(po_cand) >= 5 and not has_label_contamination("place_of_origin", po_cand):
                cleaned["place_of_origin"] = po_cand
                raw["place_of_origin"] = layout_raw.get("place_of_origin") or po_cand

        # 3. Nơi thường trú: Ghép 2 dòng địa chỉ chính xác, loại bỏ số rác hạn dùng
        if layout_cleaned.get("residence"):
            res_cand = layout_cleaned["residence"]
            if len(res_cand) >= 5 and not has_label_contamination("residence", res_cand):
                cleaned["residence"] = res_cand
                raw["residence"] = layout_raw.get("residence") or res_cand
    except Exception as e:
        logger.warning(f"CCCD Layout-Aware hybrid extraction skipped due to error: {e}")

    return cleaned, raw


def extract_calibrated_cccd_fields(
    image: np.ndarray,
    fast_mode: bool = False,
) -> dict[str, str | None]:
    """Trích xuất trường CCCD sử dụng bộ ROI đã hiệu chuẩn và smart OCR."""
    cleaned, _ = extract_calibrated_cccd_fields_with_raw(image, fast_mode=fast_mode)
    return cleaned


_RE_GPLX_LIC_LABEL = re.compile(
    r"^\s*(?:"
    r"S[oôóòõọơớwul90\d]\s*[/:\-\\_|;]*\s*(?:N[o0oôó]|Nu|ND|So)[/:\-\\_|;]*"
    r"|[Nn][o0][:\-\\_|;]+"
    r"|S[oôóòõọơớwul90][:\-\\_|;]*"
    r"|5[028]\s*[/:\-\\_|;]*\s*(?:N[o0oôó]|Nu|ND|So)?[:\-\\_|;]*"
    r")\s*",
    re.IGNORECASE,
)


def _extract_gplx_license_from_text(raw_text: str | None) -> str | None:
    """Trích xuất Số GPLX độc lập boundary-aware, không cắt bừa 12 số đầu từ chuỗi dài."""
    if not raw_text:
        return None
    # 1. Tách nhãn ở đầu dòng
    text_after_label = _RE_GPLX_LIC_LABEL.sub("", raw_text).strip()
    # Loại bỏ token nhãn rác ở đuôi (vd: "Nu:", "No:", "27/03/2006")
    text_after_label = re.sub(
        r"\s*(?:Nu|No|N0|ND|DOB|\d{2}/\d{2}/\d{4})[:\-\\_|;]*\s*$",
        "",
        text_after_label,
        flags=re.IGNORECASE,
    ).strip()

    # 2. Ưu tiên khớp cụm 12 số độc lập theo word boundary trên các token
    tokens = re.split(r"[\s,;]+", text_after_label)
    for tok in tokens:
        tok_clean = re.sub(r"^[^\w]+|[^\w]+$", "", tok)
        tok_digits = re.sub(r"\D", "", tok_clean.translate(_NUMBER_DIGIT_FIXES))
        if len(tok_digits) == 12:
            return tok_digits
        if len(tok_digits) == 14 and tok_digits.startswith(("50", "52", "58")):
            return tok_digits[2:]
        if len(tok_digits) == 15 and tok_digits.startswith(("500", "520", "580")):
            return tok_digits[3:]
        if len(tok_digits) == 13 and tok_digits.startswith(("0", "5")):
            return tok_digits[1:]

    # 3. Khớp trên toàn bộ chuỗi đã lọc
    digits = re.sub(r"\D", "", text_after_label.translate(_NUMBER_DIGIT_FIXES))
    if len(digits) == 12:
        return digits
    if len(digits) == 14 and digits.startswith(("50", "52", "58")):
        return digits[2:]
    if len(digits) == 15 and digits.startswith(("500", "520", "580")):
        return digits[3:]
    if len(digits) == 13 and digits.startswith(("0", "5")):
        return digits[1:]

    # 4. Hỗ trợ GPLX 9 số cũ nếu có token 9 số độc lập
    for tok in tokens:
        tok_digits = re.sub(r"\D", "", tok.translate(_NUMBER_DIGIT_FIXES))
        if len(tok_digits) == 9:
            return tok_digits
    if len(digits) == 9:
        return digits

    return None


_RE_LA_GPLX_NAME_ANCHOR = re.compile(r"\b(?:H[oọ]\s*t[eê]n|Full\s*name|Full\s*Dere|Full\s*pame|Full\s*Datne|Full\s*barnc|Full\s*neine|Ho\s*ten|Họ\s*và\s*tên)\b", re.IGNORECASE)
_RE_LA_GPLX_DOB_ANCHOR = re.compile(r"\b(?:Ng[aà]y\s*sinh|Date\s*of\s*birth|Dete\s*of|0f\s*Birth|Date\s*0f|Date\s*of|Dete\s*of\s*Burtb|Dutc\s*of\s*Binth|Dae\s*0\?\s*Bunn|Dre\s*ol\s*Bra|Date\s*of\s*Buth|sinh\s*Dete)\b", re.IGNORECASE)
_RE_LA_GPLX_NAT_ANCHOR = re.compile(r"\b(?:Qu[oôó]c\s*t[ií]ch|Nationality|Natiopality|Nononaluty|Nataonlity|Nznonality|VI[EỆÊ]T\s*NAM|VILTNAM|VIETNAM|VIGTNAM|VIGINAM)\b", re.IGNORECASE)
_RE_LA_GPLX_ADDR_ANCHOR = re.compile(r"\b(?:N[oơ]i\s*c[uư]\s*tr[uú]|Address|Addres|Addrcss|Addtess|Zởress|c[uư]\s*tr[uú]|Nai\s*cu|1cu|ưúAddress|Nol\s*cu\s*uu|Noi\s*cu\s*uu|Nui\s*\(u\s*ưÚ)\b", re.IGNORECASE)
_RE_LA_GPLX_BOTTOM_ANCHOR = re.compile(
    r"\b(?:ng[aàá]y|date|month|th[aá]ng|thang|n[aăâ]m|year|ear|202\d|GI[AÁ]M\s*Đ?ỐC|GLIM|CLAM|PH[OÓ]|SỞ|GTVT|CỤC|KÝ|SIGN|DOC|Het\s*Dveng|Hat\s*Dvong|2614|06\s*n|Aya1Mate|\?Othan|moni|doic|Fsui|ndurfrar|ruo\s*ouMiDoc|Fo\s*ciM\s*DoC|FBOCLGI|TEO\s*GLM|sontk|hanc|man|Hạng|Class)\b",
    re.IGNORECASE,
)
_RE_LA_GPLX_LIC_NUM_NOISE = re.compile(r"\b(?:\d{12}|\d{9,11}|S[oôó0]\s*(?:[/:\-\\_|]*\s*)?(?:No|N0|NO|SW|SỔ|SO)|S[oôó0]l\s*NO)\b", re.IGNORECASE)


def extract_gplx_layout_aware(
    norm_img: np.ndarray,
    reader: Any | None = None,
) -> tuple[dict[str, str | None], dict[str, str | None]]:
    """Trích xuất các trường GPLX (Số GPLX, Họ tên, Ngày sinh, Nơi cư trú) bằng Dynamic Info Block OCR (Anchor-Based)."""
    h, w = norm_img.shape[:2]
    y1, y2 = int(0.18 * h), int(0.92 * h)
    x1, x2 = int(0.25 * w), int(0.98 * w)
    info_block = norm_img[y1:y2, x1:x2]

    if reader is None:
        from services.ocr_service import reader as default_reader
        reader = default_reader

    try:
        dets = reader.readtext(info_block)
    except Exception as e:
        logger.warning(f"EasyOCR readtext on GPLX info block failed: {e}")
        return {}, {}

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
            "xmid": (bx_min + bx_max) / 2.0,
        })

    cleaned_res: dict[str, str | None] = {"license_number": None, "full_name": None, "date_of_birth": None, "address": None}
    raw_res: dict[str, str | None] = {"license_number": None, "full_name": None, "date_of_birth": None, "address": None}

    # 1. Số GPLX: tìm box ở dải ymid 0.25 - 0.38
    for b in boxes:
        if 0.25 <= b["ymid"] <= 0.38 and b["xmax"] >= 0.45:
            lic_cand = _extract_gplx_license_from_text(b["text"])
            if lic_cand and len(lic_cand) in (9, 12):
                cleaned_res["license_number"] = lic_cand
                raw_res["license_number"] = b["text"]
                break

    # Tìm Anchors cho Họ tên, Ngày sinh, Quốc tịch, Địa chỉ và Chân trang
    name_anchor_box = None
    dob_anchor_box = None
    nat_anchor_box = None
    addr_anchor_box = None
    bottom_anchor_box = None

    for b in boxes:
        txt = b["text"]
        ymid = b["ymid"]
        xmid = b["xmid"]

        if 0.28 <= ymid <= 0.42 and xmid < 0.55 and _RE_LA_GPLX_NAME_ANCHOR.search(txt):
            if name_anchor_box is None or b["xmax"] > name_anchor_box["xmax"]:
                name_anchor_box = b
        if 0.35 <= ymid <= 0.49 and xmid < 0.58 and _RE_LA_GPLX_DOB_ANCHOR.search(txt):
            if dob_anchor_box is None or ymid < dob_anchor_box["ymid"]:
                dob_anchor_box = b
        if 0.45 <= ymid <= 0.58 and _RE_LA_GPLX_NAT_ANCHOR.search(txt):
            if nat_anchor_box is None or ymid < nat_anchor_box["ymid"]:
                nat_anchor_box = b
        if 0.49 <= ymid <= 0.68 and xmid < 0.58 and _RE_LA_GPLX_ADDR_ANCHOR.search(txt):
            if addr_anchor_box is None or ymid > addr_anchor_box["ymid"]:
                addr_anchor_box = b
        if ymid >= 0.635 and _RE_LA_GPLX_BOTTOM_ANCHOR.search(txt):
            if bottom_anchor_box is None or b["ymin"] < bottom_anchor_box["ymin"]:
                bottom_anchor_box = b

    # 2. Dynamic Họ và tên
    y_min_name = (name_anchor_box["ymin"] - 0.02) if name_anchor_box else 0.31
    y_max_name = (dob_anchor_box["ymin"] + 0.01) if dob_anchor_box else 0.42
    x_min_name = (name_anchor_box["xmax"] - 0.02) if name_anchor_box else 0.48

    name_boxes = []
    for b in boxes:
        if name_anchor_box and b == name_anchor_box:
            continue
        txt = b["text"]
        if _RE_LA_GPLX_LIC_NUM_NOISE.search(txt) or re.search(r"\b\d{2}/\d{2}", txt):
            continue
        if y_min_name <= b["ymid"] <= y_max_name:
            if b["xmid"] >= x_min_name or b["xmin"] >= 0.46:
                alphas = [c for c in txt if c.isalpha()]
                if alphas and (sum(1 for c in alphas if c.isupper()) / len(alphas) >= 0.40):
                    name_boxes.append(b)

    name_boxes.sort(key=lambda b: (round(b["ymid"], 2), b["xmin"]))
    raw_dyn_name = " ".join(b["text"] for b in name_boxes) if name_boxes else None
    if raw_dyn_name:
        cl_dyn_name, _, is_clean = clean_full_name(raw_dyn_name)
        if cl_dyn_name and len(cl_dyn_name.split()) >= 2:
            cleaned_res["full_name"] = cl_dyn_name
            raw_res["full_name"] = raw_dyn_name

    # 3. Dynamic Ngày sinh
    y_min_dob = (dob_anchor_box["ymin"] - 0.02) if dob_anchor_box else 0.38
    y_max_dob = (nat_anchor_box["ymin"] + 0.015) if nat_anchor_box else 0.52
    for b in boxes:
        if y_min_dob <= b["ymid"] <= y_max_dob and b["xmid"] >= 0.50:
            d_cand = _parse_date_with_calendar_check(b["text"])
            if d_cand:
                cleaned_res["date_of_birth"] = d_cand
                raw_res["date_of_birth"] = b["text"]
                break

    # 4. Dynamic Nơi cư trú
    if addr_anchor_box:
        y_min_addr = addr_anchor_box["ymin"] - 0.01
        x_min_first_line = addr_anchor_box["xmax"] - 0.02
    else:
        y_min_addr = (nat_anchor_box["ymax"] if nat_anchor_box else 0.54)
        x_min_first_line = 0.48

    if bottom_anchor_box:
        y_max_addr = min(0.645, bottom_anchor_box["ymin"] + 0.01)
    else:
        y_max_addr = 0.645

    addr_candidate_boxes = []
    for b in boxes:
        if addr_anchor_box and b == addr_anchor_box:
            continue
        txt = b["text"]
        ymid = b["ymid"]

        if not (y_min_addr <= ymid <= y_max_addr):
            continue
        if _RE_LA_GPLX_NAT_ANCHOR.search(txt) and ymid < 0.57:
            continue
        if _RE_LA_GPLX_BOTTOM_ANCHOR.search(txt) and ymid >= 0.635:
            continue
        if _RE_LA_GPLX_ADDR_ANCHOR.search(txt) and b["xmin"] < 0.55:
            continue

        if addr_anchor_box and abs(ymid - addr_anchor_box["ymid"]) < 0.035:
            if b["xmid"] < x_min_first_line and b["xmin"] < 0.40:
                continue

        if b["xmin"] < 0.35:
            continue

        addr_candidate_boxes.append(b)

    lines = _cluster_boxes_into_lines(addr_candidate_boxes, y_threshold=0.028)
    lines.sort(key=lambda line: sum(b["ymid"] for b in line) / len(line))

    ordered_tokens = []
    for line in lines:
        line.sort(key=lambda b: b["xmin"])
        line_str = " ".join(b["text"] for b in line)
        cl_line, _, _ = clean_gplx_address(line_str)
        if cl_line:
            ordered_tokens.append(cl_line)

    if ordered_tokens:
        raw_combined = ", ".join(ordered_tokens)
        raw_res["address"] = raw_combined
        cl_addr, _, _ = clean_gplx_address(raw_combined)
        cleaned_res["address"] = cl_addr

    return cleaned_res, raw_res


def _select_dob_candidate(
    static_val: str | None,
    static_raw: str | None,
    dyn_val: str | None,
    dyn_raw: str | None,
) -> tuple[str | None, str | None, bool]:
    """Lựa chọn candidate tối ưu cho Ngày sinh GPLX."""
    s_clean = _parse_date_with_calendar_check(static_val or static_raw)
    d_clean = _parse_date_with_calendar_check(dyn_val or dyn_raw)

    s_valid = s_clean is not None
    d_valid = d_clean is not None

    if s_valid and d_valid:
        if s_clean == d_clean:
            return s_clean, static_raw or dyn_raw, False
        else:
            return d_clean, dyn_raw, True

    if d_valid and not s_valid:
        return d_clean, dyn_raw, False

    if s_valid and not d_valid:
        return s_clean, static_raw, False

    return d_clean or s_clean or dyn_val or static_val, dyn_raw or static_raw, True


def _select_license_candidate(
    static_val: str | None,
    static_raw: str | None,
    dyn_val: str | None,
    dyn_raw: str | None,
) -> tuple[str | None, str | None, bool]:
    """Lựa chọn candidate tối ưu cho Số GPLX và xác định needs_review."""
    s_valid = bool(static_val and len(static_val) in (9, 12) and not any(c.isalpha() for c in static_val))
    d_valid = bool(dyn_val and len(dyn_val) in (9, 12) and not any(c.isalpha() for c in dyn_val))

    if s_valid and d_valid:
        if static_val == dyn_val:
            return static_val, static_raw or dyn_raw, False
        else:
            # Mâu thuẫn candidate: Cả 2 đều valid nhưng khác nhau -> đánh dấu needs_review
            return dyn_val, dyn_raw, True

    if d_valid and not s_valid:
        return dyn_val, dyn_raw, False

    if s_valid and not d_valid:
        return static_val, static_raw, False

    return dyn_val or static_val, dyn_raw or static_raw, True


def _select_name_candidate(
    static_val: str | None,
    static_raw: str | None,
    dyn_val: str | None,
    dyn_raw: str | None,
) -> tuple[str | None, str | None, bool]:
    """Lựa chọn candidate tối ưu cho Họ và tên tổng quát."""
    def _score_name(val: str | None) -> float:
        if not val:
            return -10.0
        words = val.split()
        if len(words) < 2:
            return -5.0
        if has_label_contamination("full_name", val):
            return -8.0
        score = 2.0
        if all(w.isalpha() for w in words):
            score += 2.0
        if 2 <= len(words) <= 5:
            score += 1.0
        return score

    s_score = _score_name(static_val)
    d_score = _score_name(dyn_val)

    s_ok = s_score > 0
    d_ok = d_score > 0

    if s_ok and d_ok:
        if static_val == dyn_val:
            return static_val, static_raw or dyn_raw, False
        len_s = len(static_val.split())
        len_d = len(dyn_val.split())
        if len_d > len_s:
            return dyn_val, dyn_raw, False
        elif len_s > len_d:
            return static_val, static_raw, False
        else:
            if d_score >= s_score:
                return dyn_val, dyn_raw, False
            else:
                return static_val, static_raw, False

    if d_ok and not s_ok:
        return dyn_val, dyn_raw, False

    if s_ok and not d_ok:
        return static_val, static_raw, False

    return dyn_val or static_val, dyn_raw or static_raw, True


def _select_address_candidate(
    static_val: str | None,
    static_raw: str | None,
    dyn_val: str | None,
    dyn_raw: str | None,
) -> tuple[str | None, str | None, bool]:
    """Lựa chọn candidate tối ưu cho Nơi cư trú."""
    def _cross_contam(s: str | None) -> bool:
        if not s:
            return False
        return bool(_RE_LA_GPLX_BOTTOM_ANCHOR.search(s) or _RE_LA_GPLX_NAT_ANCHOR.search(s))

    def _score_addr(val: str | None) -> float:
        if not val or len(val) < 5:
            return -10.0
        if _cross_contam(val):
            return -8.0
        if has_label_contamination("address", val):
            return -5.0
        score = 3.0
        if "," in val:
            score += 2.0
        if len(val) >= 15:
            score += 1.0
        return score

    s_score = _score_addr(static_val)
    d_score = _score_addr(dyn_val)

    s_ok = s_score > 0
    d_ok = d_score > 0

    if s_ok and d_ok:
        if static_val == dyn_val:
            return static_val, static_raw or dyn_raw, False
        if d_score >= s_score:
            return dyn_val, dyn_raw, False
        else:
            return static_val, static_raw, False

    if d_ok and not s_ok:
        return dyn_val, dyn_raw, False

    if s_ok and not d_ok:
        return static_val, static_raw, False

    if d_score >= s_score:
        return dyn_val or static_val, dyn_raw or static_raw, True
    else:
        return static_val or dyn_val, static_raw or dyn_raw, True


def extract_calibrated_gplx_fields_with_metadata(
    image: np.ndarray,
    fast_mode: bool = False,
) -> tuple[dict[str, str | None], dict[str, str | None], dict[str, bool]]:
    """Trích xuất trường GPLX trả về cả trường làm sạch, chuỗi thô, và cờ needs_review."""
    norm_image = _normalize_width(image)

    # 1. Số GPLX: dùng kênh Green để tương phản tối đa chữ đỏ
    def _is_valid_lic(val: str) -> bool:
        c = _extract_gplx_license_from_text(val)
        return bool(c and len(c) in (9, 12))

    lic_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "license_number",
        RECTIFIED_BOX_GPLX_LICENSE_NUMBER,
        validator=_is_valid_lic,
        custom_preprocessor=_preprocess_green_channel,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_lic = " ".join(lic_cand.parts) if lic_cand.parts else None
    license_number = _extract_gplx_license_from_text(raw_lic)

    # 2. Họ và tên: sử dụng custom_preprocessor=_preprocess_gplx_name (upscale 1.5x + CLAHE)
    name_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "full_name",
        RECTIFIED_BOX_GPLX_FULL_NAME,
        custom_preprocessor=_preprocess_gplx_name,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_full_name = " ".join(name_cand.parts) if name_cand.parts else None
    full_name, _, _ = clean_full_name(raw_full_name, lines=name_cand.lines)

    # 3. Ngày sinh
    def _is_valid_dob(val: str) -> bool:
        return DATE_PATTERN.search(val) is not None or _parse_date_string(val) is not None

    dob_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "date_of_birth",
        RECTIFIED_BOX_GPLX_DATE_OF_BIRTH,
        validator=_is_valid_dob,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_dob = " ".join(dob_cand.parts) if dob_cand.parts else None
    date_of_birth = _parse_date_with_calendar_check(raw_dob)

    # 4. Quốc tịch
    nat_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "nationality",
        RECTIFIED_BOX_GPLX_NATIONALITY,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_nationality = " ".join(nat_cand.parts) if nat_cand.parts else None
    nationality = "Việt Nam" if any("VIET" in p.upper() or "NAM" in p.upper() for p in nat_cand.parts) else None

    # 5. Địa chỉ
    addr_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "address",
        RECTIFIED_BOX_GPLX_ADDRESS,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_address = " ".join(addr_cand.parts) if addr_cand.parts else None
    address, _, _ = clean_gplx_address(raw_address, lines=addr_cand.lines)

    # 6. Hạng bằng
    def _is_valid_class(val: str) -> bool:
        return _normalize_class(val) is not None

    class_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "license_class",
        RECTIFIED_BOX_GPLX_CLASS,
        validator=_is_valid_class,
        min_confidence=0.15,
        custom_preprocessor=_preprocess_dot_matrix,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_class = " ".join(class_cand.parts) if class_cand.parts else None
    license_class = None
    for p in class_cand.parts:
        c = _normalize_class(p)
        if c:
            license_class = c
            break
    if not license_class and class_cand.parts:
        license_class = _normalize_class(" ".join(class_cand.parts))

    # 7. Ngày hết hạn
    def _is_valid_exp(val: str) -> bool:
        toks = _tokens(val)
        return bool(toks & {"khong", "thoi", "han"}) or DATE_PATTERN.search(val) is not None

    exp_cand: OcrCandidate = _ocr_region_smart(
        norm_image,
        "expiry",
        RECTIFIED_BOX_GPLX_EXPIRES,
        validator=_is_valid_exp,
        min_confidence=0.15,
        fast_mode=fast_mode,
        return_candidate=True,
    )
    raw_expiry = " ".join(exp_cand.parts) if exp_cand.parts else None
    expiry = None
    joined_exp = raw_expiry or ""
    tokens_exp = _tokens(joined_exp)
    if tokens_exp & {"khong", "thoi", "han"}:
        expiry = "Không thời hạn"
    else:
        m = DATE_PATTERN.search(joined_exp)
        if m:
            expiry = f"{m.group(1)}/{m.group(2)}/{m.group(3)}"
        else:
            expiry = _parse_date_string(joined_exp)

    # 8. Cải tiến Candidate Selection: Đánh giá đa tiêu chí và xác định needs_review
    needs_review = {
        "license_number": False,
        "full_name": False,
        "date_of_birth": False,
        "nationality": False,
        "address": False,
        "license_class": False,
        "expiry": False,
    }

    try:
        dyn_clean, dyn_raw = extract_gplx_layout_aware(norm_image)

        # Số GPLX
        license_number, raw_lic, lic_review = _select_license_candidate(
            license_number, raw_lic,
            dyn_clean.get("license_number"), dyn_raw.get("license_number"),
        )
        needs_review["license_number"] = lic_review

        # Họ và tên
        full_name, raw_full_name, name_review = _select_name_candidate(
            full_name, raw_full_name,
            dyn_clean.get("full_name"), dyn_raw.get("full_name"),
        )
        needs_review["full_name"] = name_review

        # Ngày sinh
        date_of_birth, raw_dob, dob_review = _select_dob_candidate(
            date_of_birth, raw_dob,
            dyn_clean.get("date_of_birth"), dyn_raw.get("date_of_birth"),
        )
        needs_review["date_of_birth"] = dob_review

        # Địa chỉ
        address, raw_address, addr_review = _select_address_candidate(
            address, raw_address,
            dyn_clean.get("address"), dyn_raw.get("address"),
        )
        needs_review["address"] = addr_review

    except Exception as e:
        logger.warning(f"GPLX Layout-Aware hybrid extraction skipped due to error: {e}")

    cleaned = {
        "license_number": license_number,
        "full_name": full_name,
        "date_of_birth": date_of_birth,
        "nationality": nationality,
        "address": address,
        "license_class": license_class,
        "expiry": expiry,
    }
    raw = {
        "license_number": raw_lic,
        "full_name": raw_full_name,
        "date_of_birth": raw_dob,
        "nationality": raw_nationality,
        "address": raw_address,
        "license_class": raw_class,
        "expiry": raw_expiry,
    }
    return cleaned, raw, needs_review


def extract_calibrated_gplx_fields_with_raw(
    image: np.ndarray,
    fast_mode: bool = False,
) -> tuple[dict[str, str | None], dict[str, str | None]]:
    """Tương thích ngược: Trích xuất trường GPLX trả về (cleaned_fields, raw_fields)."""
    cleaned, raw, _ = extract_calibrated_gplx_fields_with_metadata(image, fast_mode=fast_mode)
    return cleaned, raw


def extract_calibrated_gplx_fields(
    image: np.ndarray,
    fast_mode: bool = False,
) -> dict[str, str | None]:
    """Trích xuất trường GPLX sử dụng bộ ROI đã hiệu chuẩn và smart OCR."""
    cleaned, _ = extract_calibrated_gplx_fields_with_raw(image, fast_mode=fast_mode)
    return cleaned
