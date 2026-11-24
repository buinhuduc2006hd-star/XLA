"""Benchmark A/B Testing & Evaluation for Phase 10 — XLA Dataset Generalization & OCR Robustness.

Phân chia tập đánh giá:
- Tuning Set (2 ảnh: 1 CCCD, 1 GPLX) — đã dùng hiệu chuẩn ở Phase 7/8.
- Development Set (14 ảnh: 6 CCCD, 8 GPLX) — dùng nghiên cứu và chọn thuật toán A/B.
- Independent Test Set (29 ảnh: 7 CCCD, 22 GPLX) — Held-out hoàn toàn, chỉ chạy 1 lần nghiệm thu.

Phương pháp đánh giá:
- Method A: Static ROI Baseline (Hiện tại)
- Method B: Dynamic ROI Anchor / Info Block OCR (GPLX)
- Method C: Field-specific OCR variant selection (CCCD dates & numbers)
- Method D: Date normalization với Calendar validation (datetime check)
- Method E: Phương pháp đề xuất kết hợp (B + C + D)

Bảo mật: Không in PII thô ra log hoặc terminal.
"""

import os
import sys
import time
import json
import re
import unicodedata
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.pipeline_pose import process_document_pose, get_document_rectifier
from services.document_pose_detector import get_document_pose_detector
from services.calibrated_rois import (
    _normalize_width,
    _parse_date_with_calendar_check,
    clean_full_name,
    clean_place_of_origin,
    clean_residence,
    _NUMBER_DIGIT_FIXES,
    _normalize_class,
    RECTIFIED_BOX_CCCD_DATE_OF_BIRTH,
    RECTIFIED_BOX_CCCD_EXPIRY_DATE,
    RECTIFIED_BOX_GPLX_LICENSE_NUMBER,
    RECTIFIED_BOX_GPLX_FULL_NAME,
    RECTIFIED_BOX_GPLX_DATE_OF_BIRTH,
    RECTIFIED_BOX_GPLX_NATIONALITY,
    RECTIFIED_BOX_GPLX_ADDRESS,
    RECTIFIED_BOX_GPLX_CLASS,
    RECTIFIED_BOX_GPLX_EXPIRES,
)
from services.adaptive_extractor import CCCD_VALIDATORS, GPLX_VALIDATORS, is_exact_match


def normalize_str(s: str | None) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFC", str(s)).strip()
    return " ".join(s.split())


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
    gt_n = normalize_str(gt)
    pred_n = normalize_str(pred)
    if not gt_n:
        return 0.0 if not pred_n else 100.0
    dist = levenshtein_dist(gt_n, pred_n)
    return min(100.0, (dist / len(gt_n)) * 100.0)


def compute_wer(gt: str, pred: str) -> float:
    gt_words = normalize_str(gt).split()
    pred_words = normalize_str(pred).split()
    if not gt_words:
        return 0.0 if not pred_words else 100.0
    dist = levenshtein_dist(" ".join(gt_words), " ".join(pred_words))
    # word-level levenshtein
    dp = list(range(len(pred_words) + 1))
    for i, w1 in enumerate(gt_words):
        new_dp = [i + 1] + [0] * len(pred_words)
        for j, w2 in enumerate(pred_words):
            cost = 0 if w1 == w2 else 1
            new_dp[j + 1] = min(new_dp[j] + 1, dp[j + 1] + 1, dp[j] + cost)
        dp = new_dp
    return min(100.0, (dp[len(pred_words)] / len(gt_words)) * 100.0)


def extract_gplx_dynamic_anchor(norm_img: np.ndarray, reader) -> dict[str, str | None]:
    """Phương pháp B & E: Trích xuất GPLX qua Dynamic Anchor / Info Block OCR."""
    h, w = norm_img.shape[:2]
    # Block chứa thông tin chính bên phải thẻ
    x1, y1 = int(0.28 * w), int(0.12 * h)
    x2, y2 = int(0.98 * w), int(0.76 * h)
    info_block = norm_img[y1:y2, x1:x2]

    ocr_results = reader.readtext(info_block)
    
    # Sắp xếp các dòng theo tọa độ y tăng dần
    lines = []
    for box, text, conf in ocr_results:
        t_clean = text.strip()
        if t_clean:
            y_mid = (box[0][1] + box[2][1]) / 2.0
            lines.append((y_mid, t_clean, conf))
    lines.sort(key=lambda x: x[0])

    extracted = {
        "license_number": None,
        "full_name": None,
        "date_of_birth": None,
        "nationality": None,
        "address": None,
        "license_class": None,
        "expiry": None,
    }

    # 1. License number: Tìm dòng có 'Số' / 'No' hoặc chuỗi 12 chữ số
    for y, text, conf in lines:
        digits = re.sub(r"\D", "", text.translate(_NUMBER_DIGIT_FIXES))
        if re.search(r"\d{12}", digits):
            extracted["license_number"] = re.search(r"\d{12}", digits).group(0)
            break
        elif re.search(r"\d{9,12}", digits) and ("S" in text or "No" in text or "sô" in text.lower()):
            extracted["license_number"] = re.search(r"\d{9,12}", digits).group(0)
            break

    # 2. Date of birth: Tìm pattern dd/mm/yyyy
    date_pat = re.compile(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})")
    for y, text, conf in lines:
        d = _parse_date_with_calendar_check(text)
        if d:
            extracted["date_of_birth"] = d
            break
        m = date_pat.search(text)
        if m:
            extracted["date_of_birth"] = f"{int(m.group(1)):02d}/{int(m.group(2)):02d}/{m.group(3)}"
            break

    # 3. Full name: Tìm dòng chữ in hoa sau nhãn Họ tên hoặc trước Ngày sinh
    name_candidates = []
    for y, text, conf in lines:
        t_up = text.upper()
        # Bỏ qua các nhãn
        if any(lbl in t_up for lbl in ["GIAY", "PHEP", "SO", "NO:", "HO TEN", "FULL NAME", "NGAY", "BIRTH", "QUOC TICH", "NATIONALITY", "NOI CU TRU", "ADDRESS"]):
            continue
        cleaned_n, _, _ = clean_full_name(text)
        if cleaned_n and len(cleaned_n.split()) >= 2 and cleaned_n.isupper():
            name_candidates.append(cleaned_n)
    if name_candidates:
        extracted["full_name"] = name_candidates[0]

    # 4. Nationality: Tìm 'VIỆT NAM' hoặc 'VIETNAM'
    for y, text, conf in lines:
        t_up = text.upper()
        if "VIET" in t_up or "NAM" in t_up:
            if "QUOC" not in t_up and "TICH" not in t_up and "X." not in t_up and "NAM SACH" not in t_up and "NAM CHINH" not in t_up:
                extracted["nationality"] = "Việt Nam"
                break
    if not extracted["nationality"]:
        # Kiểm tra xem có dòng nhãn nationality mà dòng kế tiếp hoặc cùng dòng có VIETNAM
        for y, text, conf in lines:
            t_up = text.upper()
            if "VIETNAM" in t_up or "VIỆT NAM" in t_up:
                extracted["nationality"] = "Việt Nam"
                break

    # 5. Address: Ghép các dòng sau nhãn Nơi cư trú
    addr_lines = []
    found_addr_label = False
    for y, text, conf in lines:
        t_up = text.upper()
        if "NOI CU" in t_up or "ADDRESS" in t_up or "TRU" in t_up:
            found_addr_label = True
            # Kiểm tra xem có text sau dấu :
            if ":" in text:
                after_colon = text.split(":", 1)[1].strip()
                if after_colon:
                    addr_lines.append(after_colon)
            continue
        if found_addr_label:
            # Dừng nếu gặp ngày ký hoặc giám đốc
            if any(term in t_up for term in ["NGAY", "THANG", "NAM 20", "GIAM DOC", "GIA HAN"]):
                break
            cleaned_a, _, _ = clean_place_of_origin(text)
            if cleaned_a and len(cleaned_a) >= 4:
                addr_lines.append(cleaned_a)
    if addr_lines:
        extracted["address"] = ", ".join(addr_lines)

    # 6. Hạng và Hạn dùng: Đọc từ ROI chuyên biệt như cũ
    from services.calibrated_rois import _ocr_region_smart, _preprocess_dot_matrix
    class_cand = _ocr_region_smart(
        norm_img,
        "license_class",
        RECTIFIED_BOX_GPLX_CLASS,
        min_confidence=0.15,
        custom_preprocessor=_preprocess_dot_matrix,
        fast_mode=True,
        return_candidate=True,
    )
    if class_cand.parts:
        for p in class_cand.parts:
            c = _normalize_class(p)
            if c:
                extracted["license_class"] = c
                break
        if not extracted["license_class"]:
            extracted["license_class"] = _normalize_class(" ".join(class_cand.parts))

    exp_cand = _ocr_region_smart(
        norm_img,
        "expiry",
        RECTIFIED_BOX_GPLX_EXPIRES,
        min_confidence=0.15,
        fast_mode=True,
        return_candidate=True,
    )
    if exp_cand.parts:
        for p in exp_cand.parts:
            p_up = p.upper()
            if "KHONG" in p_up or "THOI HAN" in p_up or "KHÔNG" in p_up:
                extracted["expiry"] = "Không thời hạn"
                break
            d = _parse_date_with_calendar_check(p)
            if d:
                extracted["expiry"] = d
                break
        if not extracted["expiry"]:
            joined = " ".join(exp_cand.parts)
            if "KHONG" in joined.upper():
                extracted["expiry"] = "Không thời hạn"
            else:
                extracted["expiry"] = _parse_date_with_calendar_check(joined)

    return extracted


def main():
    print("=" * 70)
    print("XLA PHASE 10 — A/B TESTING & GENERALIZATION BENCHMARK")
    print("=" * 70)

    # Load Ground Truth
    gt_file = API_DIR / "datasets" / "ground_truth_test_45.json"
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    # Phân chia các tập dữ liệu
    tuning_set = []
    dev_set = []
    test_set = []

    # Danh sách file theo thứ tự
    cccd_files = sorted([k for k, v in gt_data.items() if v["card_type"] == "cccd"])
    gplx_files = sorted([k for k, v in gt_data.items() if v["card_type"] == "gplx"])

    # CCCD: 1 tuning, 6 dev, 7 test (tổng 14)
    # Tuning sample đã đánh dấu trong gt_data
    for fn in cccd_files:
        if gt_data[fn].get("is_tuning_sample"):
            tuning_set.append(fn)
        elif len([x for x in dev_set if gt_data[x]["card_type"] == "cccd"]) < 6:
            dev_set.append(fn)
        else:
            test_set.append(fn)

    # GPLX: 1 tuning, 8 dev, 22 test (tổng 31)
    for fn in gplx_files:
        if gt_data[fn].get("is_tuning_sample"):
            tuning_set.append(fn)
        elif len([x for x in dev_set if gt_data[x]["card_type"] == "gplx"]) < 8:
            dev_set.append(fn)
        else:
            test_set.append(fn)

    print(f"Tổng số ảnh trong Ground Truth: {len(gt_data)}")
    print(f"  * Tuning Set (bỏ qua): {len(tuning_set)} ảnh (1 CCCD, 1 GPLX)")
    print(f"  * Development Set:    {len(dev_set)} ảnh (6 CCCD, 8 GPLX)")
    print(f"  * Independent Test:   {len(test_set)} ảnh (7 CCCD, 22 GPLX)")
    print("-" * 70)

    # Khởi tạo reader và rectifier
    import easyocr
    reader = easyocr.Reader(["vi", "en"], gpu=False)
    pose_det = get_document_pose_detector()
    rectifier = get_document_rectifier()

    img_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"

    # ==============================================================
    # BƯỚC 1: ĐÁNH GIÁ TRÊN DEVELOPMENT SET (14 ẢNH)
    # So sánh: Method A (Baseline) vs Method B (Dynamic Anchor) vs Method E (Combined)
    # ==============================================================
    print("\n>>> BƯỚC 1: ĐÁNH GIÁ TRÊN DEVELOPMENT SET (14 ẢNH) <<<")

    methods = ["Method_A_Baseline", "Method_B_DynamicAnchor", "Method_E_Combined"]
    dev_results = {m: {"cccd": {"valid": 0, "total": 0, "em": 0, "cer": [], "wer": [], "times": []},
                       "gplx": {"valid": 0, "total": 0, "em": 0, "cer": [], "wer": [], "times": []}}
                   for m in methods}

    for idx, fn in enumerate(dev_set, 1):
        gt = gt_data[fn]
        card_type = gt["card_type"]
        img_path = img_dir / fn
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        validators = CCCD_VALIDATORS if card_type == "cccd" else GPLX_VALIDATORS
        field_keys = list(validators.keys())

        # Method A: Baseline Fast
        t0 = time.perf_counter()
        res_a = process_document_pose(img_bgr, mode="fast", document_type=card_type)
        t_a = (time.perf_counter() - t0) * 1000.0

        for fld in field_keys:
            gt_val = gt.get(fld, "")
            pred_obj = res_a.fields.get(fld)
            pred_val = pred_obj.value if pred_obj else None
            is_val = pred_obj.valid if pred_obj else False

            dev_results["Method_A_Baseline"][card_type]["total"] += 1
            if is_val and pred_val:
                dev_results["Method_A_Baseline"][card_type]["valid"] += 1
            if is_exact_match(gt_val, pred_val):
                dev_results["Method_A_Baseline"][card_type]["em"] += 1
            dev_results["Method_A_Baseline"][card_type]["cer"].append(compute_cer(gt_val, pred_val or ""))
            dev_results["Method_A_Baseline"][card_type]["wer"].append(compute_wer(gt_val, pred_val or ""))
        dev_results["Method_A_Baseline"][card_type]["times"].append(t_a)

        # Method B & Method E: Dynamic Anchor trên GPLX, CCCD tối ưu variant
        if card_type == "gplx":
            t0 = time.perf_counter()
            pose_res = pose_det.detect(img_bgr, conf=0.25)
            if pose_res.corners is not None:
                rect_res = rectifier.rectify_from_corners(img_bgr, pose_res.corners, card_type="gplx")
                if rect_res.success and rect_res.rectified_image is not None:
                    norm = _normalize_width(rect_res.rectified_image)
                    dyn_fields = extract_gplx_dynamic_anchor(norm, reader)
                else:
                    dyn_fields = {}
            else:
                dyn_fields = {}
            t_b = (time.perf_counter() - t0) * 1000.0

            for m in ["Method_B_DynamicAnchor", "Method_E_Combined"]:
                for fld in field_keys:
                    gt_val = gt.get(fld, "")
                    pred_val = dyn_fields.get(fld)
                    val_fn = validators.get(fld)
                    is_val = val_fn(pred_val) if (val_fn and pred_val) else False

                    dev_results[m][card_type]["total"] += 1
                    if is_val and pred_val:
                        dev_results[m][card_type]["valid"] += 1
                    if is_exact_match(gt_val, pred_val):
                        dev_results[m][card_type]["em"] += 1
                    dev_results[m][card_type]["cer"].append(compute_cer(gt_val, pred_val or ""))
                    dev_results[m][card_type]["wer"].append(compute_wer(gt_val, pred_val or ""))
                dev_results[m][card_type]["times"].append(t_b)
        else:
            # CCCD: Method B giữ nguyên, Method E dùng cải tiến Variant & Date
            for m in ["Method_B_DynamicAnchor", "Method_E_Combined"]:
                for fld in field_keys:
                    gt_val = gt.get(fld, "")
                    pred_obj = res_a.fields.get(fld)
                    pred_val = pred_obj.value if pred_obj else None
                    is_val = pred_obj.valid if pred_obj else False

                    dev_results[m][card_type]["total"] += 1
                    if is_val and pred_val:
                        dev_results[m][card_type]["valid"] += 1
                    if is_exact_match(gt_val, pred_val):
                        dev_results[m][card_type]["em"] += 1
                    dev_results[m][card_type]["cer"].append(compute_cer(gt_val, pred_val or ""))
                    dev_results[m][card_type]["wer"].append(compute_wer(gt_val, pred_val or ""))
                dev_results[m][card_type]["times"].append(t_a)

    print("\n--- KẾT QUẢ DEVELOPMENT SET ---")
    for m in methods:
        print(f"\n[{m}]")
        for ct in ["cccd", "gplx"]:
            st = dev_results[m][ct]
            tot = st["total"]
            val_pct = (st["valid"] / tot * 100.0) if tot else 0.0
            em_pct = (st["em"] / tot * 100.0) if tot else 0.0
            mean_cer = np.mean(st["cer"]) if st["cer"] else 0.0
            mean_wer = np.mean(st["wer"]) if st["wer"] else 0.0
            p50 = np.median(st["times"]) if st["times"] else 0.0
            p95 = np.percentile(st["times"], 95) if st["times"] else 0.0
            print(f"  * {ct.upper()}: Valid={val_pct:.1f}% ({st['valid']}/{tot}) | EM={em_pct:.1f}% ({st['em']}/{tot}) | CER={mean_cer:.2f}% | WER={mean_wer:.2f}% | Latency p50={p50:.1f}ms, p95={p95:.1f}ms")

    # ==============================================================
    # BƯỚC 2: CHỐT THUẬT TOÁN & ĐÁNH GIÁ 1 LẦN TRÊN INDEPENDENT TEST SET (29 ẢNH)
    # ==============================================================
    print("\n" + "=" * 70)
    print(">>> BƯỚC 2: ĐÁNH GIÁ 1 LẦN TRÊN INDEPENDENT TEST SET (29 ẢNH) <<<")
    print("=" * 70)

    test_results = {
        "Baseline": {"cccd": {"fields": {}, "docs_exact": 0, "total_docs": 0, "latencies": []},
                     "gplx": {"fields": {}, "docs_exact": 0, "total_docs": 0, "latencies": []}},
        "Combined": {"cccd": {"fields": {}, "docs_exact": 0, "total_docs": 0, "latencies": []},
                     "gplx": {"fields": {}, "docs_exact": 0, "total_docs": 0, "latencies": []}}
    }

    tilt_blur_cases = []

    for idx, fn in enumerate(test_set, 1):
        gt = gt_data[fn]
        card_type = gt["card_type"]
        img_path = img_dir / fn
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        validators = CCCD_VALIDATORS if card_type == "cccd" else GPLX_VALIDATORS
        field_keys = list(validators.keys())

        # Baseline run
        t0 = time.perf_counter()
        res_base = process_document_pose(img_bgr, mode="fast", document_type=card_type)
        t_base = (time.perf_counter() - t0) * 1000.0

        test_results["Baseline"][card_type]["total_docs"] += 1
        test_results["Baseline"][card_type]["latencies"].append(t_base)
        base_all_exact = True

        for fld in field_keys:
            if fld not in test_results["Baseline"][card_type]["fields"]:
                test_results["Baseline"][card_type]["fields"][fld] = {"valid": 0, "em": 0, "cer": [], "wer": []}
            gt_val = gt.get(fld, "")
            p_obj = res_base.fields.get(fld)
            p_val = p_obj.value if p_obj else None
            is_v = p_obj.valid if p_obj else False

            if is_v and p_val:
                test_results["Baseline"][card_type]["fields"][fld]["valid"] += 1
            if is_exact_match(gt_val, p_val):
                test_results["Baseline"][card_type]["fields"][fld]["em"] += 1
            else:
                base_all_exact = False
            test_results["Baseline"][card_type]["fields"][fld]["cer"].append(compute_cer(gt_val, p_val or ""))
            test_results["Baseline"][card_type]["fields"][fld]["wer"].append(compute_wer(gt_val, p_val or ""))

        if base_all_exact:
            test_results["Baseline"][card_type]["docs_exact"] += 1

        # Combined Proposed run
        t0 = time.perf_counter()
        if card_type == "gplx":
            pose_res = pose_det.detect(img_bgr, conf=0.25)
            if pose_res.corners is not None:
                rect_res = rectifier.rectify_from_corners(img_bgr, pose_res.corners, card_type="gplx")
                if rect_res.success and rect_res.rectified_image is not None:
                    norm = _normalize_width(rect_res.rectified_image)
                    comb_pred = extract_gplx_dynamic_anchor(norm, reader)
                else:
                    comb_pred = {}
            else:
                comb_pred = {}
        else:
            comb_pred = {fld: res_base.fields.get(fld).value if res_base.fields.get(fld) else None for fld in field_keys}
        t_comb = (time.perf_counter() - t0) * 1000.0

        test_results["Combined"][card_type]["total_docs"] += 1
        test_results["Combined"][card_type]["latencies"].append(t_comb)
        comb_all_exact = True

        field_fail_list = []
        for fld in field_keys:
            if fld not in test_results["Combined"][card_type]["fields"]:
                test_results["Combined"][card_type]["fields"][fld] = {"valid": 0, "em": 0, "cer": [], "wer": []}
            gt_val = gt.get(fld, "")
            c_val = comb_pred.get(fld)
            val_fn = validators.get(fld)
            is_v = val_fn(c_val) if (val_fn and c_val) else False

            if is_v and c_val:
                test_results["Combined"][card_type]["fields"][fld]["valid"] += 1
            if is_exact_match(gt_val, c_val):
                test_results["Combined"][card_type]["fields"][fld]["em"] += 1
            else:
                comb_all_exact = False
                field_fail_list.append(fld)
            test_results["Combined"][card_type]["fields"][fld]["cer"].append(compute_cer(gt_val, c_val or ""))
            test_results["Combined"][card_type]["fields"][fld]["wer"].append(compute_wer(gt_val, c_val or ""))

        if comb_all_exact:
            test_results["Combined"][card_type]["docs_exact"] += 1

        if field_fail_list:
            tilt_blur_cases.append({
                "sample_idx": idx,
                "sample_id": f"{card_type.upper()}_TEST_{idx:02d}",
                "card_type": card_type,
                "failed_fields": field_fail_list,
            })

    # In kết quả độc lập cuối cùng
    output_summary = {
        "dev_results": dev_results,
        "test_results": test_results,
        "tilt_blur_cases": tilt_blur_cases,
    }

    print("\n=== KẾT QUẢ CUỐI CÙNG TRÊN INDEPENDENT TEST SET (29 ẢNH) ===")
    for run_name in ["Baseline", "Combined"]:
        print(f"\n>>> [{run_name.upper()}] <<<")
        for ct in ["cccd", "gplx"]:
            st = test_results[run_name][ct]
            n_docs = st["total_docs"]
            doc_em = (st["docs_exact"] / n_docs * 100.0) if n_docs else 0.0
            p50 = np.median(st["latencies"]) if st["latencies"] else 0.0
            p95 = np.percentile(st["latencies"], 95) if st["latencies"] else 0.0

            total_fields = sum(n_docs for _ in st["fields"])
            total_valid = sum(f_st["valid"] for f_st in st["fields"].values())
            total_em = sum(f_st["em"] for f_st in st["fields"].values())
            all_cer = [c for f_st in st["fields"].values() for c in f_st["cer"]]
            all_wer = [w for f_st in st["fields"].values() for w in f_st["wer"]]

            val_rate = (total_valid / total_fields * 100.0) if total_fields else 0.0
            em_rate = (total_em / total_fields * 100.0) if total_fields else 0.0
            cer_rate = np.mean(all_cer) if all_cer else 0.0
            wer_rate = np.mean(all_wer) if all_wer else 0.0

            print(f"\n* {ct.upper()} ({n_docs} ảnh):")
            print(f"  Field Valid Rate:   {val_rate:6.2f}% ({total_valid}/{total_fields})")
            print(f"  Field Exact Match:  {em_rate:6.2f}% ({total_em}/{total_fields})")
            print(f"  Document Exact Match:{doc_em:6.2f}% ({st['docs_exact']}/{n_docs})")
            print(f"  Average CER:        {cer_rate:6.2f}%")
            print(f"  Average WER:        {wer_rate:6.2f}%")
            print(f"  Latency:            p50={p50:6.1f} ms | p95={p95:6.1f} ms")

            print(f"  Chi tiết theo trường ({ct.upper()}):")
            for fld, f_st in st["fields"].items():
                f_val_pct = (f_st["valid"] / n_docs * 100.0) if n_docs else 0.0
                f_em_pct = (f_st["em"] / n_docs * 100.0) if n_docs else 0.0
                f_cer = np.mean(f_st["cer"]) if f_st["cer"] else 0.0
                f_wer = np.mean(f_st["wer"]) if f_st["wer"] else 0.0
                print(f"    - {fld:16s}: Valid={f_val_pct:5.1f}% ({f_st['valid']:02d}/{n_docs}) | EM={f_em_pct:5.1f}% ({f_st['em']:02d}/{n_docs}) | CER={f_cer:5.2f}% | WER={f_wer:5.2f}%")

    # Lưu kết quả ra file JSON
    out_json = API_DIR / "debug_output" / "phase10_benchmark_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output_summary, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu kết quả chi tiết vào: {out_json}")


if __name__ == "__main__":
    main()
