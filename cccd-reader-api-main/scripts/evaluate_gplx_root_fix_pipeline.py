"""Đánh giá toàn diện GPLX Root Fix qua pipeline chính thức process_document_pose(mode='accurate').
Bảo mật: Không in PII.
"""

from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.pipeline_pose import process_document_pose
from services.field_cleaner import has_label_contamination


def compute_cer(pred: str | None, ref: str | None) -> float:
    if not ref:
        return 0.0 if not pred else 1.0
    if not pred:
        return 1.0
    p = pred.strip().lower()
    r = ref.strip().lower()
    m, n = len(p), len(r)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if p[i - 1] == r[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return min(1.0, dp[m][n] / len(r))


def compute_wer(pred: str | None, ref: str | None) -> float:
    if not ref:
        return 0.0 if not pred else 1.0
    if not pred:
        return 1.0
    p_words = [w for w in re.split(r"[,\s]+", pred.strip().lower()) if w]
    r_words = [w for w in re.split(r"[,\s]+", ref.strip().lower()) if w]
    m, n = len(p_words), len(r_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if p_words[i - 1] == r_words[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return min(1.0, dp[m][n] / len(r_words))


def main():
    img_dir = API_DIR / "datasets" / "document_pose" / "images" / "test"
    gt_file = API_DIR / "datasets" / "ground_truth_test_45.json"
    out_dir = API_DIR / "debug_output" / "gplx_root_fix"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    gplx_items = [
        (fn, data) for fn, data in gt_data.items()
        if data.get("card_type") == "gplx" and (img_dir / fn).exists()
    ]

    print("=" * 80)
    print(f"EVALUATION: PIPELINE CHÍNH THỨC TRÊN {len(gplx_items)} MẪU GPLX TEST (ACCURATE MODE)")
    print("=" * 80)

    lic_cers, lic_wers, lic_ems, lic_valids, lic_reviews = [], [], [], [], []
    name_cers, name_wers, name_ems, name_valids, name_contams, name_reviews = [], [], [], [], [], []
    dob_cers, dob_wers, dob_ems, dob_valids, dob_contams, dob_reviews = [], [], [], [], [], []
    addr_cers, addr_wers, addr_ems, addr_valids, addr_contams, addr_crosses, addr_reviews = [], [], [], [], [], [], []
    latencies = []

    per_sample_results = []

    for idx, (fn, gt) in enumerate(gplx_items, 1):
        img = cv2.imread(str(img_dir / fn))
        t0 = time.perf_counter()
        res = process_document_pose(img, document_type="gplx", mode="accurate")
        latency = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency)

        fields = res.fields if hasattr(res, "fields") else res.get("fields", {})

        # 1. License number
        f_lic = fields.get("license_number")
        p_lic = getattr(f_lic, "value", None) if hasattr(f_lic, "value") else (f_lic.get("value") if isinstance(f_lic, dict) else None)
        v_lic = getattr(f_lic, "valid", False) if hasattr(f_lic, "valid") else (f_lic.get("valid", False) if isinstance(f_lic, dict) else False)
        rev_lic = getattr(f_lic, "needs_review", False) if hasattr(f_lic, "needs_review") else (f_lic.get("needs_review", False) if isinstance(f_lic, dict) else False)
        gt_lic = gt.get("license_number")

        l_cer = compute_cer(p_lic, gt_lic)
        l_wer = compute_wer(p_lic, gt_lic)
        l_em = bool(p_lic and gt_lic and p_lic.strip() == gt_lic.strip())
        lic_cers.append(l_cer)
        lic_wers.append(l_wer)
        lic_ems.append(l_em)
        lic_valids.append(v_lic)
        lic_reviews.append(rev_lic)

        # 2. Full name
        f_name = fields.get("full_name")
        p_name = getattr(f_name, "value", None) if hasattr(f_name, "value") else (f_name.get("value") if isinstance(f_name, dict) else None)
        v_name = getattr(f_name, "valid", False) if hasattr(f_name, "valid") else (f_name.get("valid", False) if isinstance(f_name, dict) else False)
        rev_name = getattr(f_name, "needs_review", False) if hasattr(f_name, "needs_review") else (f_name.get("needs_review", False) if isinstance(f_name, dict) else False)
        gt_name = gt.get("full_name")

        n_cer = compute_cer(p_name, gt_name)
        n_wer = compute_wer(p_name, gt_name)
        n_em = bool(p_name and gt_name and p_name.strip().lower() == gt_name.strip().lower())
        n_contam = has_label_contamination("full_name", p_name)

        name_cers.append(n_cer)
        name_wers.append(n_wer)
        name_ems.append(n_em)
        name_valids.append(v_name)
        name_contams.append(n_contam)
        name_reviews.append(rev_name)

        # 3. Date of birth
        f_dob = fields.get("date_of_birth")
        p_dob = getattr(f_dob, "value", None) if hasattr(f_dob, "value") else (f_dob.get("value") if isinstance(f_dob, dict) else None)
        v_dob = getattr(f_dob, "valid", False) if hasattr(f_dob, "valid") else (f_dob.get("valid", False) if isinstance(f_dob, dict) else False)
        rev_dob = getattr(f_dob, "needs_review", False) if hasattr(f_dob, "needs_review") else (f_dob.get("needs_review", False) if isinstance(f_dob, dict) else False)
        gt_dob = gt.get("date_of_birth")

        d_cer = compute_cer(p_dob, gt_dob)
        d_wer = compute_wer(p_dob, gt_dob)
        d_em = bool(p_dob and gt_dob and p_dob.strip() == gt_dob.strip())
        d_contam = bool(p_dob and any(k in p_dob.upper() for k in ["VIETNAM", "VIỆT NAM", "NATIONALITY", "QUỐC TỊCH"]))

        dob_cers.append(d_cer)
        dob_wers.append(d_wer)
        dob_ems.append(d_em)
        dob_valids.append(v_dob)
        dob_contams.append(d_contam)
        dob_reviews.append(rev_dob)

        # 4. Address
        f_addr = fields.get("address")
        p_addr = getattr(f_addr, "value", None) if hasattr(f_addr, "value") else (f_addr.get("value") if isinstance(f_addr, dict) else None)
        v_addr = getattr(f_addr, "valid", False) if hasattr(f_addr, "valid") else (f_addr.get("valid", False) if isinstance(f_addr, dict) else False)
        rev_addr = getattr(f_addr, "needs_review", False) if hasattr(f_addr, "needs_review") else (f_addr.get("needs_review", False) if isinstance(f_addr, dict) else False)
        gt_addr = gt.get("address")

        a_cer = compute_cer(p_addr, gt_addr)
        a_wer = compute_wer(p_addr, gt_addr)
        a_em = bool(p_addr and gt_addr and p_addr.strip().lower() == gt_addr.strip().lower())
        a_contam = has_label_contamination("address", p_addr)
        a_cross = bool(p_addr and any(k in p_addr.lower() for k in ["giám đốc", "ngày 20", "tháng 08", "quốc tịch", "việt nam"]))

        addr_cers.append(a_cer)
        addr_wers.append(a_wer)
        addr_ems.append(a_em)
        addr_valids.append(v_addr)
        addr_contams.append(a_contam)
        addr_crosses.append(a_cross)
        addr_reviews.append(rev_addr)

        per_sample_results.append({
            "idx": idx,
            "filename": fn,
            "latency_ms": latency,
            "license": {"pred": p_lic, "valid": v_lic, "em": l_em, "cer": l_cer, "rev": rev_lic},
            "name": {"pred": p_name, "valid": v_name, "em": n_em, "cer": n_cer, "rev": rev_name},
            "dob": {"pred": p_dob, "valid": v_dob, "em": d_em, "cer": d_cer, "rev": rev_dob},
            "address": {"pred": p_addr, "valid": v_addr, "em": a_em, "cer": a_cer, "cross": a_cross, "rev": rev_addr},
        })

        print(
            f"[{idx:02d}/31] Lic: '{p_lic}' (EM:{l_em}) | "
            f"Name: '{p_name}' (CER:{n_cer:.2f}) | "
            f"DOB: '{p_dob}' (EM:{d_em}) | "
            f"Addr: '{p_addr}' (CER:{a_cer:.2f})"
        )

    N = len(gplx_items)
    metrics_summary = {
        "num_samples": N,
        "mean_latency_ms": float(np.mean(latencies)),
        "license_number": {
            "mean_cer": float(np.mean(lic_cers)),
            "mean_wer": float(np.mean(lic_wers)),
            "exact_match_rate": sum(lic_ems) / N,
            "exact_match_count": sum(lic_ems),
            "valid_rate": sum(lic_valids) / N,
            "needs_review_rate": sum(lic_reviews) / N,
        },
        "full_name": {
            "mean_cer": float(np.mean(name_cers)),
            "mean_wer": float(np.mean(name_wers)),
            "exact_match_rate": sum(name_ems) / N,
            "exact_match_count": sum(name_ems),
            "valid_rate": sum(name_valids) / N,
            "contamination_rate": sum(name_contams) / N,
            "needs_review_rate": sum(name_reviews) / N,
        },
        "date_of_birth": {
            "mean_cer": float(np.mean(dob_cers)),
            "mean_wer": float(np.mean(dob_wers)),
            "exact_match_rate": sum(dob_ems) / N,
            "exact_match_count": sum(dob_ems),
            "valid_rate": sum(dob_valids) / N,
            "contamination_rate": sum(dob_contams) / N,
            "needs_review_rate": sum(dob_reviews) / N,
        },
        "address": {
            "mean_cer": float(np.mean(addr_cers)),
            "mean_wer": float(np.mean(addr_wers)),
            "exact_match_rate": sum(addr_ems) / N,
            "exact_match_count": sum(addr_ems),
            "valid_rate": sum(addr_valids) / N,
            "contamination_rate": sum(addr_contams) / N,
            "cross_contamination_rate": sum(addr_crosses) / N,
            "needs_review_rate": sum(addr_reviews) / N,
        },
        "samples": per_sample_results,
    }

    with open(out_dir / "evaluation_metrics.json", "w", encoding="utf-8") as jf:
        json.dump(metrics_summary, jf, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print("TỔNG KẾT PIPELINE CHÍNH THỨC SAU KHI SỬA ROOT FIX & UNIVERSAL OPTIMIZATION:")
    print("=" * 80)
    print(f"Mean Latency: {np.mean(latencies):.1f} ms")
    print(f"license_number:")
    print(f"  Mean CER: {np.mean(lic_cers)*100:.2f}% | Mean WER: {np.mean(lic_wers)*100:.2f}%")
    print(f"  Exact Match: {sum(lic_ems)}/{N} ({sum(lic_ems)/N*100:.1f}%)")
    print(f"  Valid Rate: {sum(lic_valids)}/{N} ({sum(lic_valids)/N*100:.1f}%)")
    print(f"  Needs Review Rate: {sum(lic_reviews)}/{N} ({sum(lic_reviews)/N*100:.1f}%)")
    print(f"full_name:")
    print(f"  Mean CER: {np.mean(name_cers)*100:.2f}% | Mean WER: {np.mean(name_wers)*100:.2f}%")
    print(f"  Exact Match: {sum(name_ems)}/{N} ({sum(name_ems)/N*100:.1f}%)")
    print(f"  Valid Rate: {sum(name_valids)}/{N} ({sum(name_valids)/N*100:.1f}%)")
    print(f"  Contamination Rate: {sum(name_contams)}/{N} ({sum(name_contams)/N*100:.1f}%)")
    print(f"  Needs Review Rate: {sum(name_reviews)}/{N} ({sum(name_reviews)/N*100:.1f}%)")
    print(f"date_of_birth:")
    print(f"  Mean CER: {np.mean(dob_cers)*100:.2f}% | Mean WER: {np.mean(dob_wers)*100:.2f}%")
    print(f"  Exact Match: {sum(dob_ems)}/{N} ({sum(dob_ems)/N*100:.1f}%)")
    print(f"  Valid Rate: {sum(dob_valids)}/{N} ({sum(dob_valids)/N*100:.1f}%)")
    print(f"  Contamination Rate: {sum(dob_contams)}/{N} ({sum(dob_contams)/N*100:.1f}%)")
    print(f"  Needs Review Rate: {sum(dob_reviews)}/{N} ({sum(dob_reviews)/N*100:.1f}%)")
    print(f"address:")
    print(f"  Mean CER: {np.mean(addr_cers)*100:.2f}% | Mean WER: {np.mean(addr_wers)*100:.2f}%")
    print(f"  Exact Match: {sum(addr_ems)}/{N} ({sum(addr_ems)/N*100:.1f}%)")
    print(f"  Valid Rate: {sum(addr_valids)}/{N} ({sum(addr_valids)/N*100:.1f}%)")
    print(f"  Contamination Rate: {sum(addr_contams)}/{N} ({sum(addr_contams)/N*100:.1f}%)")
    print(f"  Cross-Contamination: {sum(addr_crosses)}/{N} ({sum(addr_crosses)/N*100:.1f}%)")
    print(f"  Needs Review Rate: {sum(addr_reviews)}/{N} ({sum(addr_reviews)/N*100:.1f}%)")


if __name__ == "__main__":
    main()
