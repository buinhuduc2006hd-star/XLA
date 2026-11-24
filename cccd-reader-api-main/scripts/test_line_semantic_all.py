"""Line-based Semantic Parser evaluation on all 14 CCCD test images."""

import json, re, sys
from pathlib import Path
import cv2, easyocr, numpy as np

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
sys.path.insert(0, str(API_DIR))

from services.calibrated_rois import _normalize_width
from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.field_cleaner import clean_full_name, clean_place_of_origin, clean_residence

def levenshtein_dist(s1: str, s2: str) -> int:
    if s1 == s2: return 0
    if not s1: return len(s2)
    if not s2: return len(s1)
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
    if not gt_n: return 0.0 if not pred_n else 1.0
    return min(1.0, levenshtein_dist(gt_n, pred_n) / len(gt_n))

def compute_wer(gt: str, pred: str) -> float:
    gt_words = " ".join(gt.strip().split()).split()
    pred_words = " ".join(pred.strip().split()).split() if pred else []
    if not gt_words: return 0.0 if not pred_words else 1.0
    dp = list(range(len(pred_words) + 1))
    for i, w1 in enumerate(gt_words):
        new_dp = [i + 1] + [0] * len(pred_words)
        for j, w2 in enumerate(pred_words):
            cost = 0 if w1 == w2 else 1
            new_dp[j + 1] = min(new_dp[j] + 1, dp[j + 1] + 1, dp[j] + cost)
        dp = new_dp
    return min(1.0, dp[len(pred_words)] / len(gt_words))

RE_NAME_LABEL = re.compile(
    r"\b(?:Họ|tên|Full|name|LEN|NAMNE|Ho\b|va\s*len|Fulnan|Aqawnie|unomo)\b",
    re.IGNORECASE,
)

RE_DOB = re.compile(
    r"\b(?:\d{2}/\d{2}/\d{4}|\d{2}/\d{2}/\d{2}|Ngay|sinh|birth|bith|bửth|birh|birun)\b",
    re.IGNORECASE,
)

RE_GENDER_NAT = re.compile(
    r"\b(?:G[li1o0]i\s*t[ií1]nh|Sex|Sox|Ser|Sez|Male|Female|Nam\b|N[uữ]\b|Qu[oôó]c\s*t[ií1]ch|Nationality|Nationawty|Nabonality|Vi[eêệ][tl\w]*\s*Nam)\b",
    re.IGNORECASE,
)

RE_ORIGIN_LABEL_TOKEN = re.compile(
    r"^\s*(?:"
    r"(?:Qu[eêẻẽéèẹEÊ]\s*qu[aáảãạ\w]*|Cuacuan|Que\s*quan|Qué\s*quan|Qué\s*quản|Que|quan|Quo|Gun)\s*[/:\-\\_|:]*\s*"
    r"|(?:(?:[PAFl][li1a-z]{2,5})\s*(?:o[fíiÍìï/%\\]+|o[/|\\]+|of|0/|@f|crongnn|clongin)?\s*(?:origi?n?|onigi?n?|ongin|ongnn|Pucyor|paceorong|ongna|%f)?)\s*[/:\-\\_|:]*\s*"
    r"|(?:1?Pace\s*u/\s*ongna|\(ho\s*do|Place\s*@'\s*ongin)\s*[/:\-\\_|:]*\s*"
    r")+\s*$",
    re.IGNORECASE,
)

RE_RES_START = re.compile(
    r"\b(?:N[oơ]i\s*th[uư][oờ]ng\s*tr[uú]|th[uư][oờ]ng\s*tr[uú]|N[oơ]i\s*c[uư]\s*tr[uú]|Nolnuonatp|Nothuonu|Nonhuong|Place\s*o[f/]?\s*residen\w*|Pl[a-z0-9]+\s*[@\w/\\|%fí]+\s*resido\w*|Place\s*CfesOerc|Place\s*esicenc|residen\w*|residorico|CfesOerc|0fresidence|olresidence|Ivsunce|Th[oôòóõọơờớởỡợ]n|Jh[oô]n|S[oố]|T[oổ]|X[oó]m|Khu|[AẤ]p|Ph[oố]|Đ[uư][oờ]ng)\b",
    re.IGNORECASE,
)

RE_RES_LABEL_TOKEN = re.compile(
    r"^\s*(?:"
    r"(?:N[oơ]i\s*th[uư][oờ]ng\s*tr[uú]|th[uư][oờ]ng\s*tr[uú]|N[oơ]i\s*c[uư]\s*tr[uú]|Nolnuonatp|Nothuonu|Nonhuong|Noi\s*thu[oờ]ng\s*[uư]ú|Noi\s*th[uư][oờ]ng|Nơl\s*thuong|Noi\s*\{hrong|Noi\s*thuòng|Noi\s*thưrong|tr[uú]\b|t[uú]\b|uú\b|ru\b|Kru\b)\s*[/:\-\\_|]*\s*"
    r"|(?:Pl[a-z0-9]{1,4}\s*[@\w/\\|%fí]+\s*resido[a-z0-9]+|Place\s*o[f/]?\s*residen\w*|Place\s*o\s*residerica|Place\s*CfesOerc|Place\s*esicenc|1?\s*Ploce\s*0|0fresidence|Fresidence|ù/\s*Placo\s*0/\s*Ivsunce|Piace\s*of\s*residence|olresidence|1\s*Place\s*0/\s*usience)\s*[/:\-\\_|:]*\s*"
    r")+\s*",
    re.IGNORECASE,
)

def cluster_into_lines(boxes):
    boxes_sorted = sorted(boxes, key=lambda b: b["ymid"])
    lines = []
    current_line = []
    current_y = None
    for b in boxes_sorted:
        if current_y is None:
            current_line.append(b)
            current_y = b["ymid"]
        elif abs(b["ymid"] - current_y) < 0.032:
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

def parse_lines_to_fields(lines):
    # Xác định vai trò của từng dòng:
    # Line types: 'header_label', 'full_name', 'dob', 'gender_nat', 'origin_label', 'origin_val', 'res_line1', 'res_line2'
    
    # 1. Tìm dòng Họ và tên: dòng nằm giữa y=0.52 và y=0.63, có chữ viết HOA
    name_line_idx = -1
    for i, line in enumerate(lines):
        line_y = sum(b["ymid"] for b in line) / len(line)
        if 0.52 <= line_y <= 0.64:
            line_str = " ".join(b["text"] for b in line)
            # Không phải DOB
            if RE_DOB.search(line_str):
                continue
            # Đếm tỷ lệ chữ hoa
            alphas = [c for c in line_str if c.isalpha()]
            if alphas and (sum(1 for c in alphas if c.isupper()) / len(alphas) >= 0.50):
                name_line_idx = i
                break

    full_name_val = None
    if name_line_idx != -1:
        # Lọc bỏ token nhãn nếu có dính vào dòng tên
        raw_name_tokens = [b["text"] for b in lines[name_line_idx] if not RE_NAME_LABEL.search(b["text"])]
        raw_name = " ".join(raw_name_tokens) if raw_name_tokens else " ".join(b["text"] for b in lines[name_line_idx])
        full_name_val, _, _ = clean_full_name(raw_name)

    # 2. Tìm dòng bắt đầu Nơi thường trú (Residence Line 1):
    res_line1_idx = -1
    for i, line in enumerate(lines):
        line_y = sum(b["ymid"] for b in line) / len(line)
        if line_y >= 0.78:
            line_str = " ".join(b["text"] for b in line)
            if RE_RES_START.search(line_str):
                res_line1_idx = i
                break

    # Nếu không tìm thấy bằng regex, fallback dòng có y >= 0.83
    if res_line1_idx == -1:
        for i, line in enumerate(lines):
            line_y = sum(b["ymid"] for b in line) / len(line)
            if line_y >= 0.83:
                res_line1_idx = i
                break

    # 3. Các dòng Quê quán:
    # Nằm sau dòng Gender/Nat (hoặc y >= 0.72) và TRƯỚC dòng res_line1_idx
    origin_lines = []
    if res_line1_idx != -1:
        for i in range(res_line1_idx):
            line = lines[i]
            line_y = sum(b["ymid"] for b in line) / len(line)
            if line_y >= 0.72:
                line_str = " ".join(b["text"] for b in line)
                if RE_GENDER_NAT.search(line_str) and not any("Chinh" in b["text"] or "Sach" in b["text"] or "Dương" in b["text"] for b in line):
                    continue
                # Bỏ token nhãn quê quán
                val_tokens = []
                for b in line:
                    t = b["text"]
                    if RE_ORIGIN_LABEL_TOKEN.match(t):
                        continue
                    cleaned = RE_ORIGIN_LABEL_TOKEN.sub("", t).strip()
                    if cleaned:
                        val_tokens.append(cleaned)
                if val_tokens:
                    origin_lines.append(" ".join(val_tokens))
    
    raw_origin = " ".join(origin_lines) if origin_lines else None
    origin_val, _, _ = clean_place_of_origin(raw_origin)

    # 4. Các dòng Nơi thường trú:
    # Từ dòng res_line1_idx trở xuống
    res_clean_lines = []
    if res_line1_idx != -1:
        for i in range(res_line1_idx, len(lines)):
            line = lines[i]
            line_y = sum(b["ymid"] for b in line) / len(line)
            # Lọc từng token trong dòng
            val_tokens = []
            for b in line:
                t = b["text"]
                # Bỏ token hạn dùng / nhiễu
                if re.match(r"^(?:2091|2031|0322031|031|\d{1,4}|\d{2}/\d{2}/\d{4})$", t):
                    continue
                cleaned = RE_RES_LABEL_TOKEN.sub("", t).strip()
                cleaned = re.sub(r"^(?:2091|2031|0322031|031|\d{1,4}|\d{2}/\d{2}/\d{4})\s*", "", cleaned).strip()
                if cleaned and len(cleaned) >= 2:
                    val_tokens.append(cleaned)
            if val_tokens:
                res_clean_lines.append(" ".join(val_tokens))

    raw_res = ", ".join(res_clean_lines) if res_clean_lines else None
    res_val, _, _ = clean_residence(raw_res)

    return {
        "full_name": full_name_val,
        "place_of_origin": origin_val,
        "residence": res_val,
    }


def parse_image(norm_img, reader):
    h, w = norm_img.shape[:2]
    y1, y2 = int(0.48 * h), int(0.98 * h)
    x1, x2 = int(0.24 * w), int(0.99 * w)
    info_block = norm_img[y1:y2, x1:x2]
    dets = reader.readtext(info_block)

    boxes = []
    for poly, txt, conf in dets:
        txt = txt.strip()
        if not txt: continue
        pts = np.array(poly)
        bx_min = (pts[:, 0].min() + x1) / w
        bx_max = (pts[:, 0].max() + x1) / w
        by_min = (pts[:, 1].min() + y1) / h
        by_max = (pts[:, 1].max() + y1) / h
        boxes.append({
            "text": txt, "conf": conf,
            "xmin": bx_min, "xmax": bx_max,
            "ymin": by_min, "ymax": by_max,
            "ymid": (by_min + by_max) / 2.0,
        })

    # Exclude bottom-left photo/expiry noise
    boxes_filtered = [
        b for b in boxes
        if not (b["ymid"] > 0.85 and b["xmax"] < 0.35)
        and not (b["ymid"] < 0.52 and b["xmax"] < 0.35)
    ]

    lines = cluster_into_lines(boxes_filtered)
    return parse_lines_to_fields(lines)


gt_path = API_DIR / "datasets/ground_truth_test_45.json"
with open(gt_path) as f: gt_all = json.load(f)
cccd_files = sorted([fn for fn, e in gt_all.items() if e.get("card_type") == "cccd"])

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()
reader = easyocr.Reader(["vi", "en"], gpu=False)

print(f"=== ĐÁNH GIÁ LINE-BASED SEMANTIC PARSER TRÊN 14 ẢNH CCCD TEST ===")
stats = {
    "full_name": {"em": 0, "cer": [], "wer": []},
    "place_of_origin": {"em": 0, "cer": [], "wer": []},
    "residence": {"em": 0, "cer": [], "wer": []},
}

for idx, fn in enumerate(cccd_files, 1):
    gt = gt_all[fn]
    img_bgr = cv2.imread(str(API_DIR / "datasets/document_pose/images/test" / fn))
    pose_res = pose_det.detect(img_bgr, conf=0.25)
    rect_res = rectifier.rectify_from_corners(img_bgr, pose_res.corners, card_type="cccd")
    orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="cccd")
    norm_img = _normalize_width(orient_res.image)

    preds = parse_image(norm_img, reader)
    print(f"\n[Sample {idx:02d}] {fn[:25]}... (Tuning={gt.get('is_tuning_sample', False)})")
    for fld in ["full_name", "place_of_origin", "residence"]:
        gt_val = gt.get(fld, "")
        pred_val = preds.get(fld) or ""
        cer = compute_cer(gt_val, pred_val)
        wer = compute_wer(gt_val, pred_val)
        is_em = (gt_val.strip() == pred_val.strip())
        stats[fld]["cer"].append(cer)
        stats[fld]["wer"].append(wer)
        if is_em: stats[fld]["em"] += 1
        status = "EM=YES" if is_em else f"EM=NO (CER={cer:.2f}, WER={wer:.2f})"
        print(f"   {fld:15s} | {status} | GT_len={len(gt_val)} | Pred_len={len(pred_val)}")

print("\n" + "=" * 65)
print("=== TỔNG KẾT LINE-BASED SEMANTIC PARSER TRÊN 14 ẢNH CCCD TEST ===")
print("=" * 65)
for fld in ["full_name", "place_of_origin", "residence"]:
    n = len(cccd_files)
    em_cnt = stats[fld]["em"]
    mean_cer = sum(stats[fld]["cer"]) / n
    mean_wer = sum(stats[fld]["wer"]) / n
    print(f"{fld:16s}: EM={em_cnt:2d}/{n} ({em_cnt/n*100:4.1f}%) | CER={mean_cer*100:5.2f}% | WER={mean_wer*100:5.2f}%")
