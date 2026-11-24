"""Thử nghiệm hoàn thiện Anchor-Based GPLX Layout Extractor:
- Khử số GPLX khỏi dòng Họ tên
- Nhóm dòng (Line Clustering) cho Địa chỉ theo thứ tự trên-dưới, trái-phải
- Chặn tuyệt đối Quốc tịch ở trên và Ngày cấp/Chữ ký ở dưới
- Kiểm thử chi tiết trên các mẫu GPLX
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.pipeline_pose import get_document_rectifier, get_orientation_corrector, get_document_pose_detector
from services.field_cleaner import clean_gplx_address, clean_full_name, has_label_contamination
from services.calibrated_rois import _cluster_boxes_into_lines, _normalize_width
from services.ocr_service import reader


_RE_NAME_ANCHOR = re.compile(r"\b(?:H[oọ]\s*t[eê]n|Full\s*name|Full\s*Dere|Full\s*pame|H[oọ]|t[eê]n)\b", re.IGNORECASE)
_RE_DOB_ANCHOR = re.compile(r"\b(?:Ng[aà]y\s*sinh|Date\s*of\s*birth|Dete\s*of|0f\s*Birth|Date\s*0f|Date\s*of)\b", re.IGNORECASE)
_RE_NAT_ANCHOR = re.compile(r"\b(?:Qu[oôó]c\s*t[ií]ch|Nationality|Natiopality|VI[EỆÊ]T\s*NAM|VILTNAM)\b", re.IGNORECASE)
_RE_ADDR_ANCHOR = re.compile(r"\b(?:N[oơ]i\s*c[uư]\s*tr[uú]|Address|Addres|Addtess|Zởress|c[uư]\s*tr[uú]|Nai\s*cu|1cu)\b", re.IGNORECASE)
_RE_BOTTOM_ANCHOR = re.compile(
    r"\b(?:ng[aàá]y|date|month|th[aá]ng|n[aăâ]m|year|ear|202\d|GI[AÁ]M\s*Đ?ỐC|GLIM|CLAM|PH[OÓ]|SỞ|GTVT|CỤC|KÝ|SIGN|DOC|Het\s*Dveng|Hat\s*Dvong|2614|06\s*n)\b",
    re.IGNORECASE,
)
_RE_LIC_NUM_NOISE = re.compile(r"\b(?:\d{12}|\d{9,11}|S[oôó]\s*/?\s*No|SW|SỔ)\b", re.IGNORECASE)


def extract_gplx_anchor_refined(norm_img: np.ndarray, ocr_reader=None):
    if ocr_reader is None:
        ocr_reader = reader

    h, w = norm_img.shape[:2]

    # Info Block: y=0.18 - 0.76, x=0.25 - 0.98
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
        ymid = (by_min + by_max) / 2.0
        xmid = (bx_min + bx_max) / 2.0
        boxes.append({
            "text": txt,
            "conf": float(conf),
            "xmin": bx_min,
            "xmax": bx_max,
            "ymin": by_min,
            "ymax": by_max,
            "ymid": ymid,
            "xmid": xmid,
        })

    # Tìm các Anchor theo thứ tự không gian
    name_anchor_box = None
    dob_anchor_box = None
    nat_anchor_box = None
    addr_anchor_box = None
    bottom_anchor_box = None

    for b in boxes:
        txt = b["text"]
        ymid = b["ymid"]
        xmid = b["xmid"]

        # Nhãn Họ tên: ymid 0.28 - 0.42, xmid < 0.55
        if 0.28 <= ymid <= 0.42 and xmid < 0.55 and _RE_NAME_ANCHOR.search(txt):
            if name_anchor_box is None or b["xmax"] > name_anchor_box["xmax"]:
                name_anchor_box = b

        # Nhãn Ngày sinh: ymid 0.35 - 0.49, xmid < 0.58
        if 0.35 <= ymid <= 0.49 and xmid < 0.58 and _RE_DOB_ANCHOR.search(txt):
            if dob_anchor_box is None or ymid < dob_anchor_box["ymid"]:
                dob_anchor_box = b

        # Nhãn Quốc tịch: ymid 0.45 - 0.58
        if 0.45 <= ymid <= 0.58 and _RE_NAT_ANCHOR.search(txt):
            if nat_anchor_box is None or ymid < nat_anchor_box["ymid"]:
                nat_anchor_box = b

        # Nhãn Nơi cư trú: ymid 0.49 - 0.68, xmid < 0.58
        if 0.49 <= ymid <= 0.68 and xmid < 0.58 and _RE_ADDR_ANCHOR.search(txt):
            if addr_anchor_box is None or ymid > addr_anchor_box["ymid"]:
                addr_anchor_box = b

        # Dòng Ngày cấp / Chữ ký bên dưới: ymid >= 0.63
        if ymid >= 0.63 and _RE_BOTTOM_ANCHOR.search(txt):
            if bottom_anchor_box is None or b["ymin"] < bottom_anchor_box["ymin"]:
                bottom_anchor_box = b

    # 1. TRÍCH XUẤT HỌ VÀ TÊN
    y_min_name = (name_anchor_box["ymin"] - 0.02) if name_anchor_box else 0.31
    y_max_name = (dob_anchor_box["ymin"] + 0.01) if dob_anchor_box else 0.42
    x_min_name = (name_anchor_box["xmax"] - 0.02) if name_anchor_box else 0.48

    name_boxes = []
    for b in boxes:
        if name_anchor_box and b == name_anchor_box:
            continue
        txt = b["text"]
        # Loại trừ số GPLX và ngày sinh
        if _RE_LIC_NUM_NOISE.search(txt) or re.search(r"\b\d{2}/\d{2}", txt):
            continue
        # Nằm trong dải Y của tên
        if y_min_name <= b["ymid"] <= y_max_name:
            if b["xmid"] >= x_min_name or b["xmin"] >= 0.46:
                alphas = [c for c in txt if c.isalpha()]
                if alphas and (sum(1 for c in alphas if c.isupper()) / len(alphas) >= 0.40):
                    name_boxes.append(b)

    name_boxes.sort(key=lambda b: (round(b["ymid"], 2), b["xmin"]))
    raw_name = " ".join(b["text"] for b in name_boxes) if name_boxes else None
    cleaned_name = None
    if raw_name:
        cl, _, _ = clean_full_name(raw_name)
        if cl and len(cl.split()) >= 2:
            cleaned_name = cl

    # 2. TRÍCH XUẤT ĐỊA CHỈ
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

        # Dòng cùng hàng với nhãn address (dòng 1)
        if addr_anchor_box and abs(ymid - addr_anchor_box["ymid"]) < 0.035:
            if b["xmid"] < x_min_first_line and b["xmin"] < 0.40:
                continue

        # Các dòng phía dưới: phải nằm trong vùng nội dung (x >= 0.35)
        if b["xmin"] < 0.35:
            continue

        addr_candidate_boxes.append(b)

    # Line clustering cho các box địa chỉ để bảo toàn thứ tự dòng
    lines = _cluster_boxes_into_lines(addr_candidate_boxes, y_threshold=0.035)
    # Sắp xếp các dòng theo Y tăng dần
    lines.sort(key=lambda line: sum(b["ymid"] for b in line) / len(line))

    ordered_tokens = []
    for line in lines:
        # Trong mỗi dòng, sắp xếp theo X tăng dần
        line.sort(key=lambda b: b["xmin"])
        line_str = " ".join(b["text"] for b in line)
        cl_line, _, _ = clean_gplx_address(line_str)
        if cl_line:
            ordered_tokens.append(cl_line)

    raw_addr = ", ".join(ordered_tokens) if ordered_tokens else None
    cleaned_addr = None
    if raw_addr:
        cl_a, _, _ = clean_gplx_address(raw_addr)
        if cl_a and len(cl_a) >= 5:
            cleaned_addr = cl_a

    return {
        "full_name": cleaned_name,
        "raw_full_name": raw_name,
        "address": cleaned_addr,
        "raw_address": raw_addr,
        "anchors": {
            "name": name_anchor_box["text"] if name_anchor_box else None,
            "dob": dob_anchor_box["text"] if dob_anchor_box else None,
            "nat": nat_anchor_box["text"] if nat_anchor_box else None,
            "addr": addr_anchor_box["text"] if addr_anchor_box else None,
            "bottom": bottom_anchor_box["text"] if bottom_anchor_box else None,
        }
    }


def test_refined():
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
    print("CHẠY THỬ NGHIỆM ANCHOR-BASED EXTRACTOR REFINED TRÊN 5 MẪU")
    print("=" * 80)

    for idx, (fn, gt) in enumerate(gplx_items[:5], 1):
        img = cv2.imread(str(img_dir / fn))
        pose_res = pose_detector.detect(img, expected_type="gplx")
        rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
        orient_res = orient.correct_orientation(rect_res.rectified_image, card_type="gplx", check_all_angles=True)
        rectified = orient_res.image

        res = extract_gplx_anchor_refined(rectified)
        print(f"\n[Mẫu {idx:02d}] {fn[:25]}...")
        print(f"  Name Pred: '{res['full_name']}'")
        print(f"  Addr Pred: '{res['address']}'")


if __name__ == "__main__":
    test_refined()
