import json

with open("cccd-reader-api-main/datasets/phase12_5_gplx_baseline.json", encoding="utf-8") as f:
    data = json.load(f)

recs = data["baseline_records"]
print(f"Tổng số bản ghi: {len(recs)}")

for r in recs[:12]:
    idx = r["index"]
    fn = r["filename"][:24]
    lic = r["fields"]["license_number"]
    name = r["fields"]["full_name"]
    addr = r["fields"]["address"]
    print(f"\n#{idx:02d} ({fn}...):")
    print(f"   LIC : pred='{lic['pred']}' | raw='{lic['raw']}' | valid={lic['valid']} | em={lic['em']} | cer={lic['cer']:.2f}")
    print(f"   NAME: pred='{name['pred']}' | raw='{name['raw']}' | valid={name['valid']} | em={name['em']} | cer={name['cer']:.2f}")
    print(f"   ADDR: pred='{addr['pred']}' | raw='{addr['raw']}' | valid={addr['valid']} | em={addr['em']} | cer={addr['cer']:.2f}")
