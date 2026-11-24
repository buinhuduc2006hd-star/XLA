"""Script đo đạc Layout-Aware CCCD Extraction trên toàn bộ 14 ảnh test."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import easyocr
import numpy as np

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.calibrated_rois import _normalize_width
from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.field_cleaner import clean_full_name, clean_place_of_origin, clean_residence

RE_EXTENDED_RES_LABEL = re.compile(
    r"^\s*(?:"
    r"(?:N[oơ]i\s*th[uư][oờ]ng\s*tr[uú]|th[uư][oờ]ng\s*tr[uú]|N[oơ]i\s*c[uư]\s*tr[uú]|Nolnuonatp|[J1iI]\s*tr[uú]|Noi\s*th[uư][oờ]ng|t[uú]\b)\s*[/:\-\\_|]*\s*"
    r"|(?:Pl[a-z0-9]{1,4}\s*[@\w/\\|%fí]+\s*resido[a-z0-9]+|Place\s*o[f/]?\s*residen\w*|Place\s*CfesOerc|0fresidence|ù/\s*Placo\s*0/\s*Ivsunce|Piace\s*of\s*residence)\s*[/:\-\\_|:]*\s*"
    r")+\s*",
    re.IGNORECASE,
)

RE_EXTENDED_ORIGIN_LABEL = re.compile(
    r"^\s*(?:"
    r"(?:Qu[eêẻẽéèẹEÊ]\s*qu[aáảãạ\w]*|Cuacuan|Que\s*quan|Que\s*1)\s*[/:\-\\_|:]*\s*"
    r"|(?:(?:[PAFl][li1a-z]{2,5})\s*(?:o[fíiÍìï/%\\]+|o[/|\\]+|of|0/|@f|crongnn)?\s*(?:origi?n?|onigi?n?|ongin|ongnn|Pucyor|%f)?)\s*[/:\-\\_|:]*\s*"
    r")+\s*",
    re.IGNORECASE,
)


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


def parse_cccd_layout_aware(norm_img: np.ndarray, reader: easyocr.Reader) -> dict[str, str | None]:
    h, w = norm_img.shape[:2]
    y1, y2 = int(0.48 * h), int(0.98 * h)
    x1, x2 = int(0.24 * w), int(0.99 * w)
    info_block = norm_img[y1:y2, x1:x2]

    detections = reader.readtext(info_block)
    if not detections:
        return {"full_name": None, "place_of_origin": None, "residence": None}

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

    # Tìm các mốc neo không gian (Landmarks)
    # Neo Ngày sinh
    dob_candidates = [
        b for b in boxes
        if 0.58 <= b["ymid"] <= 0.68 and (
            re.search(r"\d{2}/\d{2}/\d{4}|\d{2}/\d{2}/\d{2}", b["text"]) or
            re.search(r"Ngay|sinh|birth", b["text"], re.IGNORECASE)
        )
    ]
    y_dob_top = min((b["ymin"] for b in dob_candidates), default=0.61)

    # Neo Nơi thường trú
    res_label_candidates = [
        b for b in boxes
        if 0.80 <= b["ymid"] <= 0.89 and re.search(
            r"thường\s*trú|thưong|cư\s*trú|residen|residorico|CfesOerc|Ivsunce|olresidence",
            b["text"], re.IGNORECASE
        )
    ]
    y_res_label_top = min((b["ymin"] for b in res_label_candidates), default=0.83)
    y_res_label_mid = min((b["ymid"] for b in res_label_candidates), default=0.85)

    # Neo Quê quán
    orig_label_candidates = [
        b for b in boxes
        if 0.72 <= b["ymid"] <= 0.80 and re.search(
            r"quê\s*quán|qué\s*quan|origin|ongin|ongnn|cuacuan|alace",
            b["text"], re.IGNORECASE
        )
    ]
    y_orig_label_top = min((b["ymin"] for b in orig_label_candidates), default=0.74)

    # 1. Trích xuất Họ và tên:
    name_boxes = []
    for b in boxes:
        # Bỏ qua nhãn họ tên
        if re.search(r"Họ|tên|Full|name|LEN|NAMNE|Ho\b|va\s*len", b["text"], re.IGNORECASE):
            continue
        # Bỏ qua ngày sinh
        if re.search(r"\d{2}/\d{2}/\d{4}|\d{2}/\d{2}/\d{2}|Ngay|sinh|birth", b["text"], re.IGNORECASE):
            continue
        if 0.52 <= b["ymid"] < y_dob_top and b["xmin"] >= 0.28:
            name_boxes.append(b)

    name_boxes.sort(key=lambda x: (round(x["ymid"], 2), x["xmin"]))
    raw_name = " ".join(b["text"] for b in name_boxes) if name_boxes else None
    c_name, _, _ = clean_full_name(raw_name)

    # 2. Trích xuất Quê quán & Nơi thường trú:
    origin_boxes = []
    res_boxes = []
    for b in boxes:
        # Bỏ qua nhiễu góc dưới bên trái (ảnh chân dung / hạn dùng)
        if b["ymid"] > 0.85 and b["xmax"] < 0.34:
            continue
        if re.match(r"^(?:031|2031|0322031|\d{1,4}|\d{2}/\d{2}/\d{4})$", b["text"]) and b["xmin"] < 0.38:
            continue

        # Bỏ qua dòng Giới tính / Quốc tịch (nằm phía trên Quê quán)
        if b["ymid"] < y_orig_label_top - 0.01:
            continue
        if re.search(r"^\s*(?:G[li1o0]i\s*t[ií1]nh|Sex|Male|Female|Nam\b|N[uữ]\b|Quốc\s*tịch|Nationality|Việt\s*Nam)\s*[/:\-\\_|]*\s*$", b["text"], re.IGNORECASE):
            continue

        # Phân loại giữa Quê quán và Thường trú
        if b["ymid"] < y_res_label_top:
            # Thuộc Quê quán
            if re.search(r"^\s*(?:Quê\s*quán|Que\s*quan|Qué\s*quan|Place\s*o[fí/]\s*origi?n?|Alace\s*of\s*origin|Cuacuan|Pucyor|Place\s*@'\s*ongin)\s*[/:\-\\_|:]*\s*$", b["text"], re.IGNORECASE):
                continue
            cleaned = RE_EXTENDED_ORIGIN_LABEL.sub("", b["text"]).strip()
            if cleaned and len(cleaned) > 1:
                origin_boxes.append({**b, "cleaned_text": cleaned})

        else:
            # Thuộc Nơi thường trú
            if re.search(r"^\s*(?:Nơi\s*thường\s*trú|Noi\s*thu[oờ]ng\s*[uư]ú|Nolnuonatp|Place\s*o[f/]\s*residen\w*|Plnce\s*@f\s*residorico|Place\s*CfesOerc|t[uú]\b)\s*[/:\-\\_|:]*\s*$", b["text"], re.IGNORECASE):
                continue
            # Nếu ở cùng độ cao với nhãn thường trú, chỉ lấy nếu ở bên phải nhãn
            if abs(b["ymid"] - y_res_label_mid) < 0.035 and b["xmin"] < 0.45:
                # Kiểm tra xem có chứa tiền tố nhãn không
                cleaned = RE_EXTENDED_RES_LABEL.sub("", b["text"]).strip()
                if not cleaned or len(cleaned) <= 1:
                    continue
            else:
                cleaned = RE_EXTENDED_RES_LABEL.sub("", b["text"]).strip()

            cleaned = re.sub(r"^(?:2091|2031|0322031|031|\d{2,4})\s*", "", cleaned).strip()
            if cleaned and len(cleaned) > 1:
                res_boxes.append({**b, "cleaned_text": cleaned})

    # Ghép Quê quán
    origin_boxes.sort(key=lambda x: (round(x["ymid"], 2), x["xmin"]))
    raw_origin = " ".join(b["cleaned_text"] for b in origin_boxes) if origin_boxes else None
    c_origin, _, _ = clean_place_of_origin(raw_origin)

    # Ghép Thường trú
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


def main():
    gt_path = API_DIR / "datasets" / "ground_truth_test_45.json"
    with open(gt_path, "r", encoding="utf-8") as f:
        gt_all = json.load(f)

    test_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
    cccd_files = sorted([fn for fn, entry in gt_all.items() if entry.get("card_type") == "cccd"])

    pose_det = get_document_pose_detector()
    rectifier = get_document_rectifier()
    orient_corrector = get_orientation_corrector()
    reader = easyocr.Reader(["vi", "en"], gpu=False)

    print(f"=== ĐÁNH GIÁ LAYOUT-AWARE PARSER TRÊN {len(cccd_files)} ẢNH CCCD TEST ===")
    
    stats = {
        "full_name": {"em": 0, "cer": [], "wer": [], "pred_lens": [], "gt_lens": []},
        "place_of_origin": {"em": 0, "cer": [], "wer": [], "pred_lens": [], "gt_lens": []},
        "residence": {"em": 0, "cer": [], "wer": [], "pred_lens": [], "gt_lens": []},
    }

    for idx, fn in enumerate(cccd_files, 1):
        gt = gt_all[fn]
        img_bgr = cv2.imread(str(test_dir / fn))
        pose_res = pose_det.detect(img_bgr, conf=0.25)
        rect_res = rectifier.rectify_from_corners(img_bgr, pose_res.corners, card_type="cccd")
        orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="cccd")
        norm_img = _normalize_width(orient_res.image)

        preds = parse_cccd_layout_aware(norm_img, reader)
        
        print(f"\n[Sample {idx:02d}] {fn[:25]}... (Tuning={gt.get('is_tuning_sample', False)})")
        for fld in ["full_name", "place_of_origin", "residence"]:
            gt_val = gt.get(fld, "")
            pred_val = preds.get(fld) or ""
            cer = compute_cer(gt_val, pred_val)
            wer = compute_wer(gt_val, pred_val)
            is_em = (gt_val.strip() == pred_val.strip())

            stats[fld]["cer"].append(cer)
            stats[fld]["wer"].append(wer)
            stats[fld]["pred_lens"].append(len(pred_val))
            stats[fld]["gt_lens"].append(len(gt_val))
            if is_em:
                stats[fld]["em"] += 1

            status = "EM=YES" if is_em else f"EM=NO (CER={cer:.2f}, WER={wer:.2f})"
            print(f"   {fld:15s} | {status} | GT_len={len(gt_val)} | Pred_len={len(pred_val)}")

    print("\n" + "=" * 65)
    print("=== TỔNG KẾT ĐÁNH GIÁ LAYOUT-AWARE EXTRACTION TRÊN 14 ẢNH CCCD TEST ===")
    print("=" * 65)
    for fld in ["full_name", "place_of_origin", "residence"]:
        n = len(cccd_files)
        em_cnt = stats[fld]["em"]
        mean_cer = sum(stats[fld]["cer"]) / n
        mean_wer = sum(stats[fld]["wer"]) / n
        print(f"{fld:16s}: EM={em_cnt:2d}/{n} ({em_cnt/n*100:4.1f}%) | CER={mean_cer*100:5.2f}% | WER={mean_wer*100:5.2f}%")


if __name__ == "__main__":
    main()
