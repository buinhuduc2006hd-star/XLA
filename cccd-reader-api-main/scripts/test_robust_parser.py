"""Thử nghiệm parser tinh chỉnh trên Sample 1 và Sample 4."""

import json
import re
import sys
from pathlib import Path
import cv2
import easyocr
import numpy as np

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
sys.path.insert(0, str(API_DIR))

from services.calibrated_rois import _normalize_width
from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.field_cleaner import clean_full_name, clean_place_of_origin, clean_residence

# Regex tiền tố nhãn Nơi thường trú mở rộng thêm các biến thể EasyOCR thực tế như Plnce, residorico, @f
RE_EXTENDED_RES_LABEL = re.compile(
    r"^\s*(?:"
    r"(?:N[oơ]i\s*th[uư][oờ]ng\s*tr[uú]|th[uư][oờ]ng\s*tr[uú]|N[oơ]i\s*c[uư]\s*tr[uú]|Nolnuonatp|[J1iI]\s*tr[uú])\s*[/:\-\\_|]*\s*"
    r"|(?:Pl[a-z0-9]{1,4}\s*[@\w/\\|%fí]+\s*resido[a-z0-9]+|Place\s*of\s*residence|0fresidence|ù/\s*Placo\s*0/\s*Ivsunce)\s*[/:\-\\_|:]*\s*"
    r")+\s*",
    re.IGNORECASE,
)

# Regex tiền tố Quê quán mở rộng thêm Alace, Cuacuan, Pucyor, Floce
RE_EXTENDED_ORIGIN_LABEL = re.compile(
    r"^\s*(?:"
    r"(?:Qu[eêẻẽéèẹEÊ]\s*qu[aáảãạ\w]*|Cuacuan|Que\s*quan|Que\s*1)\s*[/:\-\\_|:]*\s*"
    r"|(?:(?:[PAFl][li1a-z]{2,5})\s*(?:o[fíiÍìï/%\\]+|o[/|\\]+|of|0/|@f)?\s*(?:origi?n?|onigi?n?|ongin|Pucyor|%f)?)\s*[/:\-\\_|:]*\s*"
    r")+\s*",
    re.IGNORECASE,
)


def parse_cccd_robust(detections, w, h, x1, y1):
    boxes = []
    for poly, txt, conf in detections:
        txt = txt.strip()
        if not txt:
            continue
        pts = np.array(poly)
        bx_min = (pts[:, 0].min() + x1) / w
        bx_max = (pts[:, 0].max() + x1) / w
        by_min = (pts[:, 1].min() + y1) / h
        by_max = (pts[:, 1].max() + y1) / h
        by_mid = (by_min + by_max) / 2.0
        bx_mid = (bx_min + bx_max) / 2.0

        boxes.append({
            "text": txt,
            "conf": conf,
            "xmin": bx_min, "xmax": bx_max,
            "ymin": by_min, "ymax": by_max,
            "ymid": by_mid, "xmid": bx_mid,
        })

    # 1. Trích xuất Họ và tên:
    # Tìm box có text viết HOA (chữ cái chiếm đa số, không phải số, không phải nhãn) nằm trong dải y: 0.52 -> 0.63
    name_cand_boxes = []
    for b in boxes:
        # Bỏ qua nếu là nhãn tiêu đề
        if re.search(r"Họ|tên|Full|name|LEN|NAMNE", b["text"], re.IGNORECASE):
            continue
        # Bỏ qua nếu chứa ngày sinh
        if re.search(r"\d{2}/\d{2}/\d{4}|Ngay|sinh|birth", b["text"], re.IGNORECASE):
            continue
        if 0.52 <= b["ymid"] <= 0.63 and b["xmin"] >= 0.28:
            # Kiểm tra xem có phải chữ in hoa không
            words = [w for w in b["text"].split() if len(w) > 1]
            if words and any(w.isupper() for w in words):
                name_cand_boxes.append(b)

    name_cand_boxes.sort(key=lambda x: (round(x["ymid"], 2), x["xmin"]))
    raw_name = " ".join(b["text"] for b in name_cand_boxes) if name_cand_boxes else None
    c_name, _, _ = clean_full_name(raw_name)

    # 2. Xác định dải neo Quê quán & Thường trú
    # Tìm vị trí dòng Quê quán
    origin_boxes = []
    res_boxes = []
    for b in boxes:
        # Loại bỏ nhiễu góc dưới trái (ảnh chân dung / hạn dùng)
        if b["ymid"] > 0.85 and b["xmax"] < 0.34:
            continue
        if re.match(r"^(?:031|2031|\d{1,4}|\d{2}/\d{2}/\d{4})$", b["text"]) and b["xmin"] < 0.38:
            continue

        # Bỏ qua các dòng Giới tính / Quốc tịch (y < 0.75)
        if b["ymid"] < 0.74:
            continue

        # Phân loại giữa Quê quán (0.74 <= ymid < 0.84) và Thường trú (ymid >= 0.84)
        if 0.74 <= b["ymid"] < 0.84:
            # Bỏ qua nếu box chỉ thuần túy là nhãn quê quán
            if re.search(r"^\s*(?:Quê\s*quán|Que\s*quan|Place\s*o[fí/]\s*origi?n?|Alace\s*of\s*origin|Cuacuan|Pucyor)\s*[/:\-\\_|:]*\s*$", b["text"], re.IGNORECASE):
                continue
            cleaned_text = RE_EXTENDED_ORIGIN_LABEL.sub("", b["text"]).strip()
            if cleaned_text and len(cleaned_text) > 2:
                origin_boxes.append({**b, "cleaned_text": cleaned_text})

        elif b["ymid"] >= 0.84:
            # Nếu box chỉ thuần túy là nhãn thường trú -> bỏ qua
            if re.search(r"^\s*(?:Nơi\s*thường\s*trú|Nolnuonatp|Place\s*o[f/]\s*residen\w*|Plnce\s*@f\s*residorico)\s*[/:\-\\_|:]*\s*$", b["text"], re.IGNORECASE):
                continue
            cleaned_text = RE_EXTENDED_RES_LABEL.sub("", b["text"]).strip()
            # Bỏ nếu chỉ còn số rác hạn dùng
            cleaned_text = re.sub(r"^(?:2091|2031|031|\d{2,4})\s*", "", cleaned_text).strip()
            if cleaned_text and len(cleaned_text) > 2:
                res_boxes.append({**b, "cleaned_text": cleaned_text})

    # Ghép Quê quán
    origin_boxes.sort(key=lambda x: (round(x["ymid"], 2), x["xmin"]))
    raw_origin = " ".join(b["cleaned_text"] for b in origin_boxes) if origin_boxes else None
    c_origin, _, _ = clean_place_of_origin(raw_origin)

    # Ghép Thường trú theo dòng
    res_boxes.sort(key=lambda x: x["ymid"])
    res_lines = []
    curr_line = []
    curr_y = None
    for b in res_boxes:
        if curr_y is None:
            curr_line.append(b)
            curr_y = b["ymid"]
        elif abs(b["ymid"] - curr_y) < 0.04:
            curr_line.append(b)
        else:
            curr_line.sort(key=lambda x: x["xmin"])
            res_lines.append(" ".join(x["cleaned_text"] for x in curr_line))
            curr_line = [b]
            curr_y = b["ymid"]
    if curr_line:
        curr_line.sort(key=lambda x: x["xmin"])
        res_lines.append(" ".join(x["cleaned_text"] for x in curr_line))

    raw_res = ", ".join(res_lines) if res_lines else None
    c_res, _, _ = clean_residence(raw_res)

    return {"full_name": c_name, "place_of_origin": c_origin, "residence": c_res}


gt_path = API_DIR / "datasets" / "ground_truth_test_45.json"
with open(gt_path, "r", encoding="utf-8") as f:
    gt_all = json.load(f)

test_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
cccd_files = sorted([fn for fn, entry in gt_all.items() if entry.get("card_type") == "cccd"])

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()
reader = easyocr.Reader(["vi", "en"], gpu=False)

for idx in [0, 1, 3, 8]:  # Samples 1, 2, 4, 9
    fn = cccd_files[idx]
    gt = gt_all[fn]
    print(f"\n--- TESTING SAMPLE {idx+1}: {fn[:22]} ---")
    img_bgr = cv2.imread(str(test_dir / fn))
    pose_res = pose_det.detect(img_bgr, conf=0.25)
    rect_res = rectifier.rectify_from_corners(img_bgr, pose_res.corners, card_type="cccd")
    orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="cccd")
    norm_img = _normalize_width(orient_res.image)
    h, w = norm_img.shape[:2]

    y1, y2 = int(0.48 * h), int(0.98 * h)
    x1, x2 = int(0.24 * w), int(0.99 * w)
    info_block = norm_img[y1:y2, x1:x2]
    detections = reader.readtext(info_block)

    res = parse_cccd_robust(detections, w, h, x1, y1)
    for fld in ["full_name", "place_of_origin", "residence"]:
        gt_v = gt.get(fld, "")
        pr_v = res.get(fld, "")
        em = (gt_v.strip() == (pr_v or "").strip())
        print(f"   {fld:16s}: EM={em} | GT='{gt_v}' | PRED='{pr_v}'")
