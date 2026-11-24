"""Thử nghiệm Semantic Anchor Partitioning trên 14 ảnh CCCD test."""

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

RE_NAME_LABELS = re.compile(
    r"^(?:Họ|tên|Full|name|LEN|NAMNE|Ho\b|va\s*len|Fulnan|Aqawnie|[\/\(\\\|]+)\s*",
    re.IGNORECASE,
)

RE_RES_START = re.compile(
    r"\b(?:Nơi\s*thường\s*trú|thường\s*trú|Place\s*o[f/]?\s*residen\w*|residen\w*|residorico|CfesOerc|0fresidence|olresidence|Ivsunce|Thôn|Thòn|Thon|Thón|Jhôn|Số|Tổ|Xóm|Khu|Ấp|Phố|Đường)\b",
    re.IGNORECASE,
)

RE_ORIGIN_LABELS = re.compile(
    r"^\s*(?:"
    r"(?:Qu[eêẻẽéèẹEÊ]\s*qu[aáảãạ\w]*|Cuacuan|Que\s*quan|Que\s*1)\s*[/:\-\\_|:]*\s*"
    r"|(?:(?:[PAFl][li1a-z]{2,5})\s*(?:o[fíiÍìï/%\\]+|o[/|\\]+|of|0/|@f|crongnn)?\s*(?:origi?n?|onigi?n?|ongin|ongnn|Pucyor|%f)?)\s*[/:\-\\_|:]*\s*"
    r")+\s*",
    re.IGNORECASE,
)

RE_RES_LABELS = re.compile(
    r"^\s*(?:"
    r"(?:N[oơ]i\s*th[uư][oờ]ng\s*tr[uú]|th[uư][oờ]ng\s*tr[uú]|N[oơ]i\s*c[uư]\s*tr[uú]|Nolnuonatp|[J1iI]\s*tr[uú]|Noi\s*th[uư][oờ]ng|t[uú]\b)\s*[/:\-\\_|]*\s*"
    r"|(?:Pl[a-z0-9]{1,4}\s*[@\w/\\|%fí]+\s*resido[a-z0-9]+|Place\s*o[f/]?\s*residen\w*|Place\s*CfesOerc|0fresidence|ù/\s*Placo\s*0/\s*Ivsunce|Piace\s*of\s*residence|olresidence)\s*[/:\-\\_|:]*\s*"
    r")+\s*",
    re.IGNORECASE,
)

def parse_semantic(norm_img, reader):
    h, w = norm_img.shape[:2]
    y1, y2 = int(0.48 * h), int(0.98 * h)
    x1, x2 = int(0.24 * w), int(0.99 * w)
    info_block = norm_img[y1:y2, x1:x2]
    dets = reader.readtext(info_block)
    if not dets:
        return {"full_name": None, "place_of_origin": None, "residence": None}

    boxes = []
    for poly, txt, conf in dets:
        txt = txt.strip()
        if not txt: continue
        pts = np.array(poly)
        bx_min = (pts[:, 0].min() + x1) / w
        bx_max = (pts[:, 0].max() + x1) / w
        by_min = (pts[:, 1].min() + y1) / h
        by_max = (pts[:, 1].max() + y1) / h
        by_mid = (by_min + by_max) / 2.0
        bx_mid = (bx_min + bx_max) / 2.0
        boxes.append({
            "text": txt, "conf": conf,
            "xmin": bx_min, "xmax": bx_max,
            "ymin": by_min, "ymax": by_max,
            "ymid": by_mid, "xmid": bx_mid,
        })

    # 1. Họ và tên:
    # Lấy các box trong dải 0.52 <= ymid <= 0.63, xmin >= 0.25
    name_cands = []
    for b in boxes:
        if 0.52 <= b["ymid"] <= 0.63 and b["xmin"] >= 0.25:
            # Loại bỏ nếu chứa ngày sinh
            if re.search(r"\d{2}/\d{2}/\d{4}|\d{2}/\d{2}/\d{2}|Ngay|sinh|birth", b["text"], re.IGNORECASE):
                continue
            # Loại bỏ nhãn họ tên
            if RE_NAME_LABELS.search(b["text"]):
                cleaned = RE_NAME_LABELS.sub("", b["text"]).strip()
                if cleaned and len(cleaned) >= 2:
                    name_cands.append({**b, "text": cleaned})
            else:
                name_cands.append(b)

    # Ưu tiên box viết HOA
    upper_cands = [b for b in name_cands if sum(1 for c in b["text"] if c.isupper()) >= 2]
    final_name_boxes = upper_cands if upper_cands else name_cands
    final_name_boxes.sort(key=lambda x: (round(x["ymid"], 2), x["xmin"]))
    raw_name = " ".join(b["text"] for b in final_name_boxes) if final_name_boxes else None
    c_name, _, _ = clean_full_name(raw_name)

    # 2. Quê quán và Thường trú (Semantic Split)
    # Tìm mốc phân chia: vị trí đầu tiên xuất hiện nhãn Thường trú hoặc 'Thôn/Xóm/Số...'
    # Chỉ xét các box ở nửa dưới (ymid >= 0.72)
    addr_boxes = [
        b for b in boxes
        if b["ymid"] >= 0.72 and b["xmin"] >= 0.25
        and not (b["ymid"] > 0.85 and b["xmax"] < 0.34) # Bỏ nhiễu hạn dùng
        and not re.match(r"^(?:031|2031|0322031|\d{1,4}|\d{2}/\d{2}/\d{4})$", b["text"])
        and not re.search(r"^\s*(?:G[li1o0]i\s*t[ií1]nh|Sex|Male|Female|Nam\b|N[uữ]\b|Quốc\s*tịch|Nationality|Việt\s*Nam)\s*[/:\-\\_|]*\s*$", b["text"], re.IGNORECASE)
    ]
    addr_boxes.sort(key=lambda x: (round(x["ymid"], 2), x["xmin"]))

    # Tìm index phân chia
    split_idx = -1
    for idx, b in enumerate(addr_boxes):
        if RE_RES_START.search(b["text"]):
            split_idx = idx
            break

    if split_idx != -1:
        origin_raw_boxes = addr_boxes[:split_idx]
        res_raw_boxes = addr_boxes[split_idx:]
    else:
        # Fallback theo ngưỡng y = 0.84 nếu không tìm thấy từ khóa
        origin_raw_boxes = [b for b in addr_boxes if b["ymid"] < 0.84]
        res_raw_boxes = [b for b in addr_boxes if b["ymid"] >= 0.84]

    # Làm sạch Quê quán
    cleaned_origin_parts = []
    for b in origin_raw_boxes:
        c = RE_ORIGIN_LABELS.sub("", b["text"]).strip()
        if c and len(c) > 1:
            cleaned_origin_parts.append(c)
    raw_origin = " ".join(cleaned_origin_parts) if cleaned_origin_parts else None
    c_origin, _, _ = clean_place_of_origin(raw_origin)

    # Làm sạch Thường trú
    cleaned_res_boxes = []
    for b in res_raw_boxes:
        c = RE_RES_LABELS.sub("", b["text"]).strip()
        c = re.sub(r"^(?:2091|2031|0322031|031|\d{2,4})\s*", "", c).strip()
        if c and len(c) > 1:
            cleaned_res_boxes.append({**b, "cleaned": c})

    # Ghép theo dòng
    cleaned_res_boxes.sort(key=lambda x: x["ymid"])
    res_lines = []
    curr_line = []
    curr_y = None
    for b in cleaned_res_boxes:
        if curr_y is None:
            curr_line.append(b)
            curr_y = b["ymid"]
        elif abs(b["ymid"] - curr_y) < 0.04:
            curr_line.append(b)
        else:
            curr_line.sort(key=lambda x: x["xmin"])
            res_lines.append(" ".join(x["cleaned"] for x in curr_line))
            curr_line = [b]
            curr_y = b["ymid"]
    if curr_line:
        curr_line.sort(key=lambda x: x["xmin"])
        res_lines.append(" ".join(x["cleaned"] for x in curr_line))

    raw_res = ", ".join(res_lines) if res_lines else None
    c_res, _, _ = clean_residence(raw_res)

    return {"full_name": c_name, "place_of_origin": c_origin, "residence": c_res}


gt_path = API_DIR / "datasets/ground_truth_test_45.json"
with open(gt_path) as f: gt_all = json.load(f)
cccd_files = sorted([fn for fn, e in gt_all.items() if e.get("card_type") == "cccd"])

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()
reader = easyocr.Reader(["vi", "en"], gpu=False)

print(f"=== ĐÁNH GIÁ SEMANTIC PARSER TRÊN {len(cccd_files)} ẢNH CCCD TEST ===")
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

    preds = parse_semantic(norm_img, reader)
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
print("=== TỔNG KẾT SEMANTIC PARSER TRÊN 14 ẢNH CCCD TEST ===")
print("=" * 65)
for fld in ["full_name", "place_of_origin", "residence"]:
    n = len(cccd_files)
    em_cnt = stats[fld]["em"]
    mean_cer = sum(stats[fld]["cer"]) / n
    mean_wer = sum(stats[fld]["wer"]) / n
    print(f"{fld:16s}: EM={em_cnt:2d}/{n} ({em_cnt/n*100:4.1f}%) | CER={mean_cer*100:5.2f}% | WER={mean_wer*100:5.2f}%")
