"""Script đánh giá đầy đủ giải pháp Anchor-Based & Hybrid Selection mới
trên toàn bộ 31 mẫu GPLX test để so sánh trực tiếp với Phase 12.6.
Bảo mật: Không in PII.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.pipeline_pose import get_document_rectifier, get_orientation_corrector, get_document_pose_detector
from services.field_cleaner import clean_gplx_address, clean_full_name, has_label_contamination
from services.calibrated_rois import (
    _cluster_boxes_into_lines,
    _normalize_width,
    _ocr_region_smart,
    _preprocess_gplx_name,
)
from services.ocr_service import reader


_RE_NAME_ANCHOR = re.compile(r"\b(?:H[oọ]\s*t[eê]n|Full\s*name|Full\s*Dere|Full\s*pame|H[oọ]|t[eê]n)\b", re.IGNORECASE)
_RE_DOB_ANCHOR = re.compile(r"\b(?:Ng[aà]y\s*sinh|Date\s*of\s*birth|Dete\s*of|0f\s*Birth|Date\s*0f|Date\s*of)\b", re.IGNORECASE)
_RE_NAT_ANCHOR = re.compile(r"\b(?:Qu[oôó]c\s*t[ií]ch|Nationality|Natiopality|VI[EỆÊ]T\s*NAM|VILTNAM)\b", re.IGNORECASE)
_RE_ADDR_ANCHOR = re.compile(r"\b(?:N[oơ]i\s*c[uư]\s*tr[uú]|Address|Addres|Addtess|Zởress|c[uư]\s*tr[uú]|Nai\s*cu|1cu|ưúAddress)\b", re.IGNORECASE)
_RE_BOTTOM_ANCHOR = re.compile(
    r"\b(?:ng[aàá]y|date|month|th[aá]ng|n[aăâ]m|year|ear|202\d|GI[AÁ]M\s*Đ?ỐC|GLIM|CLAM|PH[OÓ]|SỞ|GTVT|CỤC|KÝ|SIGN|DOC|Het\s*Dveng|Hat\s*Dvong|2614|06\s*n|Aya1Mate|\?Othan|Dvong|Dveng)\b",
    re.IGNORECASE,
)
_RE_LIC_NUM_NOISE = re.compile(r"\b(?:\d{12}|\d{9,11}|S[oôó]\s*/?\s*No|SW|SỔ)\b", re.IGNORECASE)

# Tọa độ Static ROI tối ưu hóa mới
EXPANDED_BOX_NAME = (0.46, 0.30, 0.92, 0.42)
EXPANDED_BOX_ADDR = (0.36, 0.540, 0.95, 0.675)


def extract_gplx_hybrid_optimized(norm_img: np.ndarray, ocr_reader=None):
    if ocr_reader is None:
        ocr_reader = reader

    h, w = norm_img.shape[:2]

    # A. STATIC ROI OCR VỚI PREPROCESSING
    # Họ và tên Static
    name_cand = _ocr_region_smart(
        norm_img,
        "full_name",
        EXPANDED_BOX_NAME,
        custom_preprocessor=_preprocess_gplx_name,
        return_candidate=True,
    )
    raw_static_name = " ".join(name_cand.parts) if name_cand.parts else ""
    cl_static_name, _, _ = clean_full_name(raw_static_name, lines=name_cand.lines)

    # Địa chỉ Static
    addr_cand = _ocr_region_smart(
        norm_img,
        "address",
        EXPANDED_BOX_ADDR,
        return_candidate=True,
    )
    raw_static_addr = " ".join(addr_cand.parts) if addr_cand.parts else ""
    cl_static_addr, _, _ = clean_gplx_address(raw_static_addr, lines=addr_cand.lines)

    # B. DYNAMIC INFO BLOCK ANCHOR OCR
    y1, y2 = int(0.18 * h), int(0.76 * h)
    x1, x2 = int(0.25 * w), int(0.98 * w)
    info_block = norm_img[y1:y2, x1:x2]

    dets = ocr_reader.readtext(info_block)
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

    # Tìm Anchors
    name_anchor_box = None
    dob_anchor_box = None
    nat_anchor_box = None
    addr_anchor_box = None
    bottom_anchor_box = None

    for b in boxes:
        txt = b["text"]
        ymid = b["ymid"]
        xmid = b["xmid"]

        if 0.28 <= ymid <= 0.42 and xmid < 0.55 and _RE_NAME_ANCHOR.search(txt):
            if name_anchor_box is None or b["xmax"] > name_anchor_box["xmax"]:
                name_anchor_box = b
        if 0.35 <= ymid <= 0.49 and xmid < 0.58 and _RE_DOB_ANCHOR.search(txt):
            if dob_anchor_box is None or ymid < dob_anchor_box["ymid"]:
                dob_anchor_box = b
        if 0.45 <= ymid <= 0.58 and _RE_NAT_ANCHOR.search(txt):
            if nat_anchor_box is None or ymid < nat_anchor_box["ymid"]:
                nat_anchor_box = b
        if 0.49 <= ymid <= 0.68 and xmid < 0.58 and _RE_ADDR_ANCHOR.search(txt):
            if addr_anchor_box is None or ymid > addr_anchor_box["ymid"]:
                addr_anchor_box = b
        if ymid >= 0.63 and _RE_BOTTOM_ANCHOR.search(txt):
            if bottom_anchor_box is None or b["ymin"] < bottom_anchor_box["ymin"]:
                bottom_anchor_box = b

    # Dynamic Họ tên
    y_min_name = (name_anchor_box["ymin"] - 0.02) if name_anchor_box else 0.31
    y_max_name = (dob_anchor_box["ymin"] + 0.01) if dob_anchor_box else 0.42
    x_min_name = (name_anchor_box["xmax"] - 0.02) if name_anchor_box else 0.48

    name_boxes = []
    for b in boxes:
        if name_anchor_box and b == name_anchor_box:
            continue
        txt = b["text"]
        if _RE_LIC_NUM_NOISE.search(txt) or re.search(r"\b\d{2}/\d{2}", txt):
            continue
        if y_min_name <= b["ymid"] <= y_max_name:
            if b["xmid"] >= x_min_name or b["xmin"] >= 0.46:
                alphas = [c for c in txt if c.isalpha()]
                if alphas and (sum(1 for c in alphas if c.isupper()) / len(alphas) >= 0.40):
                    name_boxes.append(b)

    name_boxes.sort(key=lambda b: (round(b["ymid"], 2), b["xmin"]))
    raw_dyn_name = " ".join(b["text"] for b in name_boxes) if name_boxes else None
    cl_dyn_name, _, _ = clean_full_name(raw_dyn_name) if raw_dyn_name else (None, None, False)

    # Dynamic Địa chỉ
    if addr_anchor_box:
        y_min_addr = addr_anchor_box["ymin"] - 0.01
        x_min_first_line = addr_anchor_box["xmax"] - 0.02
    else:
        y_min_addr = (nat_anchor_box["ymax"] if nat_anchor_box else 0.54)
        x_min_first_line = 0.48

    if bottom_anchor_box:
        y_max_addr = bottom_anchor_box["ymin"] + 0.015
    else:
        y_max_addr = 0.69

    addr_candidate_boxes = []
    for b in boxes:
        if addr_anchor_box and b == addr_anchor_box:
            continue
        txt = b["text"]
        ymid = b["ymid"]

        if not (y_min_addr <= ymid <= y_max_addr):
            continue
        if _RE_NAT_ANCHOR.search(txt) and ymid < 0.57:
            continue
        if _RE_BOTTOM_ANCHOR.search(txt) and ymid > 0.64:
            continue
        if _RE_ADDR_ANCHOR.search(txt) and b["xmin"] < 0.55:
            continue

        if addr_anchor_box and abs(ymid - addr_anchor_box["ymid"]) < 0.035:
            if b["xmid"] < x_min_first_line and b["xmin"] < 0.40:
                continue

        if b["xmin"] < 0.35:
            continue

        addr_candidate_boxes.append(b)

    lines = _cluster_boxes_into_lines(addr_candidate_boxes, y_threshold=0.035)
    lines.sort(key=lambda line: sum(b["ymid"] for b in line) / len(line))

    ordered_tokens = []
    for line in lines:
        line.sort(key=lambda b: b["xmin"])
        line_str = " ".join(b["text"] for b in line)
        cl_line, _, _ = clean_gplx_address(line_str)
        if cl_line:
            ordered_tokens.append(cl_line)

    raw_dyn_addr = ", ".join(ordered_tokens) if ordered_tokens else None
    cl_dyn_addr, _, _ = clean_gplx_address(raw_dyn_addr) if raw_dyn_addr else (None, None, False)

    # C. HYBRID CANDIDATE SELECTION
    # Họ và tên
    final_name = cl_static_name
    final_raw_name = raw_static_name
    static_name_contam = has_label_contamination("full_name", cl_static_name) if cl_static_name else True
    dyn_name_contam = has_label_contamination("full_name", cl_dyn_name) if cl_dyn_name else True

    if static_name_contam and not dyn_name_contam:
        final_name = cl_dyn_name
        final_raw_name = raw_dyn_name
    elif not static_name_contam and dyn_name_contam:
        final_name = cl_static_name
    elif not static_name_contam and not dyn_name_contam:
        # Cả 2 đều sạch: ưu tiên candidate có số từ >= 2 và độ dài tốt hơn
        if cl_dyn_name and len(cl_dyn_name.split()) >= 2:
            if not cl_static_name or len(cl_dyn_name) > len(cl_static_name):
                final_name = cl_dyn_name
                final_raw_name = raw_dyn_name
            else:
                final_name = cl_static_name

    # Địa chỉ
    final_addr = cl_static_addr
    final_raw_addr = raw_static_addr

    def _cross_contam(s: str | None) -> bool:
        if not s:
            return False
        return bool(_RE_BOTTOM_ANCHOR.search(s) or _RE_NAT_ANCHOR.search(s))

    static_addr_bad = bool(not cl_static_addr or has_label_contamination("address", cl_static_addr) or _cross_contam(cl_static_addr))
    dyn_addr_bad = bool(not cl_dyn_addr or has_label_contamination("address", cl_dyn_addr) or _cross_contam(cl_dyn_addr))

    if static_addr_bad and not dyn_addr_bad:
        final_addr = cl_dyn_addr
        final_raw_addr = raw_dyn_addr
    elif not static_addr_bad and dyn_addr_bad:
        final_addr = cl_static_addr
    elif not static_addr_bad and not dyn_addr_bad:
        # Cả 2 đều sạch: ưu tiên candidate có độ dài >= 12 và có dấu phẩy phân đoạn
        if cl_dyn_addr and ("," in cl_dyn_addr or len(cl_dyn_addr) >= 15):
            final_addr = cl_dyn_addr
            final_raw_addr = raw_dyn_addr
        else:
            final_addr = cl_static_addr
    else:
        # Cả 2 đều chưa hoàn hảo: chọn chuỗi ngắn hơn / ít rác hơn
        if cl_dyn_addr and cl_static_addr:
            final_addr = cl_dyn_addr if len(cl_dyn_addr) < len(cl_static_addr) else cl_static_addr
        else:
            final_addr = cl_dyn_addr or cl_static_addr

    return {
        "full_name": final_name,
        "raw_full_name": final_raw_name,
        "address": final_addr,
        "raw_address": final_raw_addr,
    }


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


def run_benchmark_on_all():
    img_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
    gt_file = API_DIR / "datasets" / "ground_truth_test_45.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    gplx_items = [
        (fn, data) for fn, data in gt_data.items()
        if data.get("card_type") == "gplx" and (img_dir / fn).exists()
    ]

    pose_detector = get_document_pose_detector()
    rectifier = get_document_rectifier()
    orient = get_orientation_corrector()

    print("=" * 80)
    print(f"BENCHMARK ĐỐI CHIẾU TRÊN TOÀN BỘ {len(gplx_items)} MẪU GPLX TEST")
    print("=" * 80)

    name_cers = []
    name_wers = []
    name_ems = []
    addr_cers = []
    addr_wers = []
    addr_ems = []
    name_contams = []
    addr_contams = []
    addr_cross_contams = []

    for idx, (fn, gt) in enumerate(gplx_items, 1):
        img = cv2.imread(str(img_dir / fn))
        pose_res = pose_detector.detect(img, expected_type="gplx")
        rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
        orient_res = orient.correct_orientation(rect_res.rectified_image, card_type="gplx", check_all_angles=True)
        rectified = orient_res.image

        res = extract_gplx_hybrid_optimized(rectified)
        p_name = res["full_name"]
        p_addr = res["address"]

        gt_name = gt.get("full_name")
        gt_addr = gt.get("address")

        # Name metrics
        n_cer = compute_cer(p_name, gt_name)
        n_wer = compute_wer(p_name, gt_name)
        n_em = bool(p_name and gt_name and p_name.strip().lower() == gt_name.strip().lower())
        n_contam = has_label_contamination("full_name", p_name)

        name_cers.append(n_cer)
        name_wers.append(n_wer)
        name_ems.append(n_em)
        name_contams.append(n_contam)

        # Addr metrics
        a_cer = compute_cer(p_addr, gt_addr)
        a_wer = compute_wer(p_addr, gt_addr)
        a_em = bool(p_addr and gt_addr and p_addr.strip().lower() == gt_addr.strip().lower())
        a_contam = has_label_contamination("address", p_addr)
        a_cross = bool(p_addr and any(k in p_addr.lower() for k in ["giám đốc", "ngày 20", "tháng 08", "quốc tịch", "việt nam"]))

        addr_cers.append(a_cer)
        addr_wers.append(a_wer)
        addr_ems.append(a_em)
        addr_contams.append(a_contam)
        addr_cross_contams.append(a_cross)

        print(f"[{idx:02d}/31] Name: '{p_name}' (CER: {n_cer:.2f}) | Addr: '{p_addr}' (CER: {a_cer:.2f})")

    N = len(gplx_items)
    print("\n" + "=" * 80)
    print("KẾT QUẢ ĐÁNH GIÁ GIẢI PHÁP ROOT FIX MỚI:")
    print("=" * 80)
    print(f"full_name: Mean CER = {np.mean(name_cers)*100:.2f}% | Mean WER = {np.mean(name_wers)*100:.2f}% | EM = {sum(name_ems)}/{N} ({sum(name_ems)/N*100:.1f}%) | Contam = {sum(name_contams)}/{N}")
    print(f"address:   Mean CER = {np.mean(addr_cers)*100:.2f}% | Mean WER = {np.mean(addr_wers)*100:.2f}% | EM = {sum(addr_ems)}/{N} ({sum(addr_ems)/N*100:.1f}%) | Contam = {sum(addr_contams)}/{N} | Cross = {sum(addr_cross_contams)}/{N}")


if __name__ == "__main__":
    run_benchmark_on_all()
