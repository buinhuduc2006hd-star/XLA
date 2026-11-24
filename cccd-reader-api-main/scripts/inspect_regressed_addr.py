import json

with open("cccd-reader-api-main/datasets/phase12_5_gplx_evaluated.json", encoding="utf-8") as f:
    data = json.load(f)
with open("cccd-reader-api-main/datasets/phase12_5_gplx_baseline.json", encoding="utf-8") as f:
    base = json.load(f)

base_map = {r["filename"]: r for r in base["baseline_records"]}
reg = data["movement"]["address"]["regressed_samples"]
print(f"Total regressed address samples: {len(reg)}")

for item in reg[:8]:
    idx = item["index"]
    r = data["records"][idx - 1]
    b = base_map[r["filename"]]
    print(f"\nSample #{idx} (CER delta: {item['delta_cer']}):")
    print(f"  BASE: '{b['fields']['address']['pred']}'")
    print(f"  NEW : '{r['fields']['address']['pred']}'")
    print(f"  GT  : '{r['fields']['address']['gt']}'")
