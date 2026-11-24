import json
import sys
from pathlib import Path
API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

import numpy as np
from services.field_cleaner import clean_gplx_address
from services.adaptive_extractor import compute_cer, compute_wer

with open("cccd-reader-api-main/datasets/phase12_5_gplx_baseline.json", encoding="utf-8") as f:
    base = json.load(f)

cers = []
wers = []
for r in base["baseline_records"]:
    raw = r["fields"]["address"]["raw"]
    gt = r["fields"]["address"]["gt"]
    cl, _, _ = clean_gplx_address(raw)
    cer = compute_cer(cl, gt)
    wer = compute_wer(cl, gt)
    cers.append(cer)
    wers.append(wer)

print(f"Mean CER Tuned Static + clean_gplx_address: {np.mean(cers)*100:.2f}% (Baseline: {base['stats']['address']['mean_cer']*100:.2f}%)")
print(f"Mean WER Tuned Static + clean_gplx_address: {np.mean(wers)*100:.2f}% (Baseline: {base['stats']['address']['mean_wer']*100:.2f}%)")
