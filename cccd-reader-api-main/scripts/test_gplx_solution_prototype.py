"""Prototype giải pháp Phase 12.5 cho GPLX:
- Tối ưu license_number (bóc nhãn Số/No trước translate, co ROI, Dynamic Info Block).
- Tối ưu full_name (co ROI tránh DOB, Dynamic Info Block theo anchor).
- Tối ưu address (thu thập dòng giữa Nơi cư trú và Ngày cấp, clean_gplx_address).
- Đo lường ngay Before vs After trên 31 mẫu GPLX test.
Bảo mật: Không in PII thô.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.calibrated_rois import (
    _normalize_width,
    _crop_region,
    _preprocess_green_channel,
    _ocr_region_smart,
    OcrCandidate,
)
from services.gplx_extractor import _NUMBER_DIGIT_FIXES
from services.field_cleaner import clean_full_name
from services.adaptive_extractor import compute_cer, compute_wer

logging.basicConfig(level=logging.WARNING)

GT_PATH = API_DIR / "datasets" / "ground_truth_test_45.json"
IMG_DIR = API_DIR / "datasets" / "document_pose" / "images" / "test"
BASELINE_PATH = API_DIR / "datasets" / "phase12_5_gplx_baseline.json"

# ===========================================================================
# 1. CÁC HÀM XỬ LÝ CHUYÊN BIỆT CHO GPLX
# ===========================================================================

# Regex bóc nhãn Số / No
RE_LIC_LABEL = re.compile(
    r"^\s*(?:S[oôóòõọơớwul90]\s*[/:\-\\_|;]*\s*N[o0oôó][:\-\\_|;]*|[Nn][o0][:\-\\_|;]+|S[oôóòõọơớwul90][:\-\\_|;]*)\s*",
    re.IGNORECASE,
)

# Regex làm sạch địa chỉ GPLX
RE_GPLX_ADDR_PREFIX = re.compile(
    r"^\s*(?:"
    r"(?:[vCco]\s+)?(?:acu)?(?:Natonality|Nationality|Netjopality|bchNationalty|Quoc\s*uch)[^:]*[:.]?\s*"
    r"|(?:VIỆTNAM|VIETNAM)\s*"
    r"|(?:[1ivC]\s+)?(?:N[oơ]i\s*c[uư]\s*tr[uú]|c[uư]\s*tr[uú]|Voi\s*c[uư]\s*t[uú]|Nai\s*cu\s*uru|No\s*cu\s*u|Nai\s*cu|tr[uú])\s*(?:[/:\-\\_|;]*\s*Address\w*)?\s*[:/\-\\_|;]*\s*"
    r"|(?:Address|Addres|Addre)\s*[:/\-\\_|;]*\s*"
    r")+\s*",
    re.IGNORECASE,
)

RE_GPLX_ADDR_SUFFIX = re.compile(
    r"(?:\s*[,/|\-\\_]*\s*(?:"
    r"(?:I?date|ngày|ngay|ndra)\s*.*"
    r"|(?:onth|month|thazamo|ZOthang|20thang|\d{1,2}thang)\b.*"
    r"|(?:n[aăâ]m\s*\)?[a-z]*\s*20\d{2}|year\s*20\d{2}|nẳmhear\s*20\d{2}|nâm\s*\)\s*ear\s*20\d{2}|\)cur\s*20\d{2})\b.*"
    r"|(?:KT\.?\s*GI[AÁ]M\s*Đ[OỐ]C|GI[AÁ]M\s*Đ[OỐ]C|PH[OÓ]\s*GI[AÁ]M\s*Đ[OỐ]C|KI\s*GLIM\s*Đ[OỚ]C|KT\s*CUM\s*D[OỐ6]C|PHO\s*GIM\s*Đ[OỐ]C|KI\s*DOC|DOC|CUM\s*DOC|Kl\s*Doc|KT\s*CUM)\b.*"
    r"|Drone"
    r"))+$",
    re.IGNORECASE,
)


def extract_gplx_license_from_raw(raw_text: str | None) -> str | None:
    if not raw_text:
        return None
    # 1. Bóc nhãn Số/No trước
    text_after_label = RE_LIC_LABEL.sub("", raw_text).strip()
    # 2. Áp dụng translate digit fixes
    digits = re.sub(r"\D", "", text_after_label.translate(_NUMBER_DIGIT_FIXES))
    # 3. Tìm chuỗi 12 chữ số
    m12 = re.search(r"\b\d{12}\b", digits) or re.search(r"\d{12}", digits)
    if m12:
        return m12.group(0)
    # Thử tìm chuỗi 9-11 chữ số nếu không có 12
    m9 = re.search(r"\b\d{9,11}\b", digits) or re.search(r"\d{9,11}", digits)
    if m9:
        return m9.group(0)
    return None


def clean_gplx_address(raw_text: str | None) -> str | None:
    if not raw_text:
        return None
    c = RE_GPLX_ADDR_PREFIX.sub("", raw_text).strip()
    c = RE_GPLX_ADDR_SUFFIX.sub("", c).strip()
    c = re.sub(r"^[,\-.:;/\\|\s]+", "", c)
    c = re.sub(r"[,\-.:;/\\|\s]+$", "", c)
    c = re.sub(r"\s*,\s*", ", ", c)
    c = re.sub(r"\s+", " ", c).strip()
    return c if len(c) >= 4 else None


def extract_gplx_enhanced(
    norm_img: np.ndarray,
    reader,
) -> tuple[dict[str, str | None], dict[str, str | None]]:
    """Trích xuất 3 trường GPLX bằng giải thuật Hybrid (Dynamic Block + Tuned Static ROI)."""
    h, w = norm_img.shape[:2]

    # --- A. Dynamic Info Block Scanning ---
    ib_x1, ib_x2 = int(0.28 * w), int(0.98 * w)
    ib_y1, ib_y2 = int(0.20 * h), int(0.78 * h)
    info_block = norm_img[ib_y1:ib_y2, ib_x1:ib_x2]

    dets = reader.readtext(info_block)

    boxes = []
    for poly, txt, conf in dets:
        txt = txt.strip()
        if not txt:
            continue
        pts = np.array(poly)
        bx_min = float((pts[:, 0].min() + ib_x1) / w)
        bx_max = float((pts[:, 0].max() + ib_x1) / w)
        by_min = float((pts[:, 1].min() + ib_y1) / h)
        by_max = float((pts[:, 1].max() + ib_y1) / h)
        boxes.append({
            "text": txt,
            "conf": float(conf),
            "xmin": bx_min,
            "xmax": bx_max,
            "ymin": by_min,
            "ymax": by_max,
            "ymid": (by_min + by_max) / 2.0,
        })

    dyn_lic = None
    dyn_name = None
    dyn_addr_parts = []

    # 1. Phân tích Số GPLX từ Dynamic Info Block
    for b in boxes:
        if 0.28 <= b["ymid"] <= 0.36 and b["xmax"] >= 0.50:
            lic_cand = extract_gplx_license_from_raw(b["text"])
            if lic_cand and len(lic_cand) == 12:
                dyn_lic = lic_cand
                break

    # 2. Phân tích Họ tên từ Dynamic Info Block
    for b in boxes:
        if 0.35 <= b["ymid"] <= 0.42 and b["xmin"] >= 0.52:
            txt = b["text"]
            # Bỏ qua nếu là số ngày tháng
            if re.search(r"\d{2}/\d{2}", txt):
                continue
            cl_name, _, _ = clean_full_name(txt)
            if cl_name and len(cl_name.split()) >= 2:
                dyn_name = cl_name
                break

    # 3. Phân tích Địa chỉ từ Dynamic Info Block
    # Tìm vùng từ y=0.56 đến trước dòng ngày cấp (thường y <= 0.67 hoặc box ở x < 0.60 ở y <= 0.73)
    addr_boxes = [
        b for b in boxes
        if (0.57 <= b["ymid"] <= 0.67)
        or (0.67 < b["ymid"] <= 0.73 and b["xmax"] < 0.60)
    ]
    # Sắp xếp theo dòng (ymid rồi xmin)
    addr_boxes.sort(key=lambda b: (round(b["ymid"], 2), b["xmin"]))
    for b in addr_boxes:
        txt = b["text"]
        # Loại bỏ nếu là nhãn Nơi cư trú
        if re.search(r"^\s*(?:N[oơ]i\s*c[uư]|Address|Nai\s*cu)\b", txt, re.IGNORECASE):
            continue
        # Loại bỏ nếu là ngày cấp hoặc chức danh ký
        if re.search(r"\b(?:ngay|date|month|thang|onth|nam|year|ear|GIAM\s*DOC|CUM\s*DOC|KI\s*DOC)\b", txt, re.IGNORECASE):
            continue
        cl_tok = clean_gplx_address(txt)
        if cl_tok:
            dyn_addr_parts.append(cl_tok)

    dyn_addr = ", ".join(dyn_addr_parts) if dyn_addr_parts else None
    if dyn_addr:
        dyn_addr = clean_gplx_address(dyn_addr)

    # --- B. Tuned Static ROI Extraction ---
    # 1. Số GPLX: ROI co chuẩn (0.48, 0.28, 0.88, 0.36)
    box_lic_tuned = (0.48, 0.28, 0.88, 0.36)
    lic_cand: OcrCandidate = _ocr_region_smart(
        norm_img,
        "license_number",
        box_lic_tuned,
        custom_preprocessor=_preprocess_green_channel,
        fast_mode=False,
        return_candidate=True,
    )
    raw_lic_static = " ".join(lic_cand.parts) if lic_cand.parts else None
    static_lic = extract_gplx_license_from_raw(raw_lic_static)

    # 2. Họ và tên: ROI co chuẩn (0.48, 0.34, 0.89, 0.42)
    box_name_tuned = (0.48, 0.34, 0.89, 0.42)
    name_cand: OcrCandidate = _ocr_region_smart(
        norm_img,
        "full_name",
        box_name_tuned,
        fast_mode=False,
        return_candidate=True,
    )
    raw_name_static = " ".join(name_cand.parts) if name_cand.parts else None
    static_name, _, _ = clean_full_name(raw_name_static)

    # 3. Địa chỉ: ROI co chuẩn (0.36, 0.57, 0.95, 0.68)
    box_addr_tuned = (0.36, 0.57, 0.95, 0.68)
    addr_cand: OcrCandidate = _ocr_region_smart(
        norm_img,
        "address",
        box_addr_tuned,
        fast_mode=False,
        return_candidate=True,
    )
    raw_addr_static = " ".join(addr_cand.parts) if addr_cand.parts else None
    static_addr = clean_gplx_address(raw_addr_static)

    # --- C. Hybrid Selection ---
    # 1. Số GPLX: Ưu tiên Dynamic Block nếu có 12 số, fallback Static
    final_lic = None
    if dyn_lic and len(dyn_lic) == 12:
        final_lic = dyn_lic
    elif static_lic and len(static_lic) == 12:
        final_lic = static_lic
    else:
        final_lic = dyn_lic or static_lic

    # 2. Họ và tên: Ưu tiên candidate sạch, đủ từ, in hoa
    final_name = None
    if dyn_name and len(dyn_name.split()) >= 2:
        final_name = dyn_name
    elif static_name and len(static_name.split()) >= 2:
        final_name = static_name
    else:
        final_name = dyn_name or static_name

    # 3. Địa chỉ: Ưu tiên candidate dài hơn và sạch hơn
    final_addr = None
    if dyn_addr and static_addr:
        # Chọn chuỗi dài hơn nếu cả hai đều sạch
        final_addr = dyn_addr if len(dyn_addr) >= len(static_addr) else static_addr
    else:
        final_addr = dyn_addr or static_addr

    cleaned = {
        "license_number": final_lic,
        "full_name": final_name,
        "address": final_addr,
    }
    raw = {
        "license_number": raw_lic_static,
        "full_name": raw_name_static,
        "address": raw_addr_static,
    }
    return cleaned, raw


def main():
    with open(GT_PATH, encoding="utf-8") as f:
        gt_data = json.load(f)

    with open(BASELINE_PATH, encoding="utf-8") as f:
        baseline_data = json.load(f)

    gplx_items = {k: v for k, v in gt_data.items() if "gplx" in k.lower()}

    pose_det = get_document_pose_detector()
    rectifier = get_document_rectifier()
    orient_corrector = get_orientation_corrector()
    from services.document_orientation import get_shared_easyocr_reader
    reader = get_shared_easyocr_reader()

    print(f"Bắt đầu benchmark giải pháp mới trên {len(gplx_items)} ảnh GPLX...")

    results = []

    for idx, (fn, gt_item) in enumerate(gplx_items.items(), 1):
        img_p = IMG_DIR / fn
        img = cv2.imread(str(img_p))
        if img is None:
            continue

        pose_res = pose_det.detect(img, expected_type="gplx")
        if not pose_res.success or pose_res.corners is None:
            continue
        rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
        if not rect_res.success or rect_res.rectified_image is None:
            continue
        orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="gplx")
        norm = _normalize_width(orient_res.image)

        cleaned, raw = extract_gplx_enhanced(norm, reader)

        rec = {"index": idx, "filename": fn, "fields": {}}
        for fld in ["license_number", "full_name", "address"]:
            pred = cleaned.get(fld)
            gt = gt_item.get(fld)
            em = bool(pred and gt and pred.strip() == gt.strip())
            cer = compute_cer(pred, gt)
            wer = compute_wer(pred, gt)
            rec["fields"][fld] = {"pred": pred, "gt": gt, "em": em, "cer": cer, "wer": wer}
        results.append(rec)
        print(f"[{idx:02d}/{len(gplx_items)}] Đã xong {fn[:25]}...")

    # So sánh với baseline
    print("\n" + "=" * 60)
    print("SO SÁNH BEFORE (BASELINE) VS AFTER (GIẢI PHÁP MỚI):")
    print("=" * 60)

    for fld in ["license_number", "full_name", "address"]:
        b_em = baseline_data["stats"][fld]["exact_match_count"]
        b_cer = baseline_data["stats"][fld]["mean_cer"] * 100
        b_wer = baseline_data["stats"][fld]["mean_wer"] * 100

        a_em = sum(1 for r in results if r["fields"][fld]["em"])
        a_cer = float(np.mean([r["fields"][fld]["cer"] for r in results])) * 100
        a_wer = float(np.mean([r["fields"][fld]["wer"] for r in results])) * 100

        print(f"\n--- Trường: {fld} ---")
        print(f"  Exact Match : Before={b_em}/31 ({b_em/31*100:.1f}%) -> After={a_em}/31 ({a_em/31*100:.1f}%)")
        print(f"  Mean CER    : Before={b_cer:.2f}% -> After={a_cer:.2f}% (Đổi {a_cer - b_cer:+.2f}%)")
        print(f"  Mean WER    : Before={b_wer:.2f}% -> After={a_wer:.2f}% (Đổi {a_wer - b_wer:+.2f}%)")


if __name__ == "__main__":
    main()
