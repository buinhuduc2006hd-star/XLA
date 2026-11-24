import json

with open("cccd-reader-api-main/datasets/phase12_baseline_results.json", encoding="utf-8") as f:
    data = json.load(f)

for rec in data["baseline_records"]:
    idx = rec.get("index", 0)
    fn = rec.get("filename", "")
    print(f"\n=== #{idx} ({fn}) ===")
    for fld in ["full_name", "place_of_origin", "residence"]:
        f_data = rec["fields"].get(fld, {})
        pred = f_data.get("pred")
        gt = f_data.get("gt")
        cer = f_data.get("cer", 0.0)
        em = f_data.get("em", False)
        print(f"  {fld:15s} | EM={em!s:5s} | CER={cer*100:5.1f}%")
        print(f"    pred: {pred}")
        print(f"    gt  : {gt}")
