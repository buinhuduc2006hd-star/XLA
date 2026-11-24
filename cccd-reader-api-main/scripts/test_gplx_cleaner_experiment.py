"""Thử nghiệm độc lập logic làm sạch clean_gplx_address trên dữ liệu raw của 31 mẫu GPLX.
Bảo mật: Không in PII thô.
"""

import json
import re

with open("cccd-reader-api-main/datasets/phase12_5_gplx_baseline.json", encoding="utf-8") as f:
    data = json.load(f)

# Regex thử nghiệm cho GPLX address
RE_GPLX_PREFIX = re.compile(
    r"^\s*(?:"
    r"(?:[vCco]\s+)?(?:acu)?(?:Natonality|Nationality|Netjopality|bchNationalty|Quoc\s*uch)[^:]*[:.]?\s*"
    r"|(?:VIỆTNAM|VIETNAM)\s*"
    r"|(?:[1ivC]\s+)?(?:N[oơ]i\s*c[uư]\s*tr[uú]|c[uư]\s*tr[uú]|Voi\s*c[uư]\s*t[uú]|Nai\s*cu\s*uru|No\s*cu\s*u|Nai\s*cu|tr[uú])\s*(?:[/:\-\\_|;]*\s*Address\w*)?\s*[:/\-\\_|;]*\s*"
    r"|(?:Address|Addres|Addre)\s*[:/\-\\_|;]*\s*"
    r")+\s*",
    re.IGNORECASE,
)

RE_GPLX_SUFFIX = re.compile(
    r"(?:\s*[,/|\-\\_]*\s*(?:"
    r"(?:I?date|ngày|ngay|ndra)\s*.*"
    r"|(?:onth|month|thazamo|ZOthang|20thang|\d{1,2}thang)\b.*"
    r"|(?:n[aăâ]m|year|ear|nẳmhear|nâm\s*\)\s*ear|\)cur)\b.*"
    r"|(?:KT\.?\s*GI[AÁ]M\s*Đ[OỐ]C|GI[AÁ]M\s*Đ[OỐ]C|PH[OÓ]\s*GI[AÁ]M\s*Đ[OỐ]C|KI\s*GLIM\s*Đ[OỚ]C|KT\s*CUM\s*D[OỐ6]C|PHO\s*GIM\s*Đ[OỐ]C|KI\s*DOC|DOC|CUM\s*DOC|Kl\s*Doc|KT\s*CUM)\b.*"
    r"|Drone"
    r"))+$",
    re.IGNORECASE,
)


def test_clean_address(raw: str) -> str:
    if not raw:
        return ""
    # 1. Bỏ tiền tố nhãn
    c = RE_GPLX_PREFIX.sub("", raw).strip()
    # 2. Bỏ hậu tố ngày cấp / chức danh
    c = RE_GPLX_SUFFIX.sub("", c).strip()
    # 3. Chuẩn hóa dấu
    c = re.sub(r"^[,\-.:;/\\|\s]+", "", c)
    c = re.sub(r"[,\-.:;/\\|\s]+$", "", c)
    c = re.sub(r"\s*,\s*", ", ", c)
    c = re.sub(r"\s+", " ", c).strip()
    return c


print("KIỂM CHỨNG LÀM SẠCH ĐỊA CHỈ TRÊN 31 MẪU BASELINE:")
print("=" * 60)
for r in data["baseline_records"][:15]:
    raw_addr = r["fields"]["address"]["raw"] or ""
    old_pred = r["fields"]["address"]["pred"] or ""
    new_clean = test_clean_address(raw_addr)
    gt_addr = r["fields"]["address"]["gt"] or ""
    print(f"\n#{r['index']:02d}:")
    print(f"  RAW : '{raw_addr[:50]}...'")
    print(f"  OLD : '{old_pred[:50]}...'")
    print(f"  NEW : '{new_clean}'")
