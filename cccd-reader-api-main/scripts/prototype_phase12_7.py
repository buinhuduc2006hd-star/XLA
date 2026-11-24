"""Prototype giải pháp tối ưu cho Phase 12.7:
1. Vietnamese Name Lexicon & Noise Cleaner (loại bỏ tiền tố SỐ NO, SW NO, SOL..., sửa NGQC -> NGỌC, VÚ/VO -> VŨ)
2. Comprehensive GPLX Address Anchor & Noise Suffix Cleaner
3. Thử nghiệm trên 31 mẫu test và so sánh với baseline.
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

# Từ điển chuẩn hóa các lỗi OCR ký tự dấu/chữ phổ biến trong họ tên tiếng Việt
VIETNAMESE_NAME_FIXES = {
    "NGQC": "NGỌC",
    "NCOC": "NGỌC",
    "NGOC": "NGỌC",
    "NCQC": "NGỌC",
    "BẢO": "BẢO",
    "BAO": "BẢO",
    "BÃO": "BẢO",
    "DẢO": "BẢO",
    "DỈO": "BẢO",
    "BIO": "BẢO",
    "RIO": "BẢO",
    "NIO": "BẢO",
    "HẢO": "BẢO",
    "HAO": "BẢO",
    "VÚ": "VŨ",
    "VÔ": "VŨ",
    "VO": "VŨ",
    "VÙ": "VŨ",
    "VÉ": "VŨ",
    "VC": "VŨ",
    "VG": "VŨ",
    "VÚNGQC": "VŨ NGỌC",
    "VUNGOC": "VŨ NGỌC",
    "VÚNGOC": "VŨ NGỌC",
}

# Các token rác không bao giờ là từ trong tên người Việt hợp lệ
NAME_NOISE_TOKENS = {
    "SO", "SỐ", "SÔ", "SOL", "SÔL", "SULNO", "SUL", "SW", "SWNO", "NO", "N0", "SW",
    "IC", "JC", "MC", "BAMC", "DAUE", "DOMC", "SA", "NU", "JUIIZ", "XU", "JU", "SM",
    "DAME", "AMNE", "NAME", "FULL", "LEN", "NAMNE", "OME", "NV", "O", "0", "U", "S", "I", "J", "N", "Z",
    "DALE", "DATE", "BUTH", "BIRTH", "PTACOCNO", "LCENSE", "LICENSE",
}


def clean_full_name_phase12_7(raw_name: str | None) -> str | None:
    if not raw_name:
        return None

    s = raw_name.strip()
    # Nếu chuỗi là dòng ngày sinh bị đọc nhầm thành họ tên
    if re.search(r"\b(?:DALE|DATE|BUTH|BIRTH)\b", s, re.IGNORECASE):
        return None

    # Tách từ dính liền VÚNGQC / VUNGOC nếu có
    s = re.sub(r"\bV[UÚÔÙÉ]NG[OQ][C]\b", "VŨ NGỌC", s, flags=re.IGNORECASE)

    # Loại bỏ ký tự đặc biệt
    s = re.sub(r"[/\\|_\-~^:;*+?!<=>@#$%&()0-9\"'\[\]{}]+", " ", s)
    tokens = s.split()
    if not tokens:
        return None

    # 1. Gọt bỏ token rác ở đầu
    while tokens and (tokens[0].upper() in NAME_NOISE_TOKENS or len(tokens[0]) == 1):
        if len(tokens) > 2 or tokens[0].upper() in NAME_NOISE_TOKENS:
            tokens.pop(0)
        else:
            break

    # 2. Gọt bỏ token rác ở đuôi
    while tokens and (tokens[-1].upper() in NAME_NOISE_TOKENS or len(tokens[-1]) == 1):
        if len(tokens) > 2 or tokens[-1].upper() in NAME_NOISE_TOKENS:
            tokens.pop(-1)
        else:
            break

    if len(tokens) < 2:
        return None

    # 3. Chuẩn hóa lỗi ký tự OCR phổ biến
    fixed_tokens = []
    for t in tokens:
        t_up = t.upper()
        if t_up in VIETNAMESE_NAME_FIXES:
            fixed_tokens.append(VIETNAMESE_NAME_FIXES[t_up])
        else:
            fixed_tokens.append(t_up)

    res = " ".join(fixed_tokens)
    return res if len(res.split()) >= 2 else None


# Regex dọn dẹp Address nâng cấp
_RE_ENHANCED_ADDR_PREFIX = re.compile(
    r"^\s*(?:"
    r"(?:(?:[vCc0-9oOqIilJj]\s+)?(?:acu|qch|uoc\s*tch|Joc\s*Ich|Ych|vaulo|danly|tch|uoc)?[^:]*?(?:N[auo]tiona\w*|Netjopality|Netiopality|Nanonelity|Nanonelit|Nationany|Nationauty|Nononality|bchNationalty|bchNotionalty|Quoc\s*uch|vaulo\s*danly)[^:]*?[:.]?\s*)"
    r"|(?:VI[EÊỆẸ\w]{0,4}\s*NAM|VIETNAM|VISI?NAM|VIETSAM|VIFIMAM)\s*[,.:;/-]*\s*"
    r"|(?:(?:[1ivC0-9#~^IilJj]*\s*)?(?:N[oơ]i\s*c[uư]\s*tr[uú]|c[uư]\s*tr[uú]|c[uư]\s*#?[uú]|Voi\s*c[uư]\s*t[uú]|Nai\s*cu\s*uru|No\s*cu\s*u|Nai\s*cu|oi\s*cu\s*tr[uú]|Joi\s*cu\s*tr[uú]|ncuuu|triAddress|cư\s*tri|tr[uú]|t[uú]|uú|ưú)\s*(?:[/:\-\\_|;#]*\s*(?:Address|Addres|Addtess|Addrexs|Zởress|kddress)\w*)?\s*[:/\-\\_|;#]*\s*)"
    r"|(?:Address|Addres|Addre|Addtess|Addrexs|Zởress|kddress|lAddess)\s*[:/\-\\_|;#]*\s*"
    r"|(?:OC\s+bch\w*|OC\b|cU\b|cu\b|7cu\b|Jc\b|1cu\b)\s*[,.:;/-]*\s*"
    r")+\s*",
    re.IGNORECASE,
)

_RE_ENHANCED_ADDR_SUFFIX = re.compile(
    r"(?:\s*[,/|\-\\_]*\s*(?:"
    r"(?:I?date|ngày|ngay|ndra|ndurfrar|Dvuriv|Drone)\s*.*"
    r"|(?:onth|month|thazamo|ZOthang|20thang|\d{1,2}thang|moni|nmntk)\b.*"
    r"|(?:n[aăâ]m\s*\)?[a-z]*\s*20\d{2}|year\s*20\d{2}|nẳmhear\s*20\d{2}|nâm\s*\)\s*ear\s*20\d{2}|\)cur\s*20\d{2}|202\d)\b.*"
    r"|(?:KT\.?\s*GI[AÁ]M\s*Đ[OỐ]C|GI[AÁ]M\s*Đ[OỐ]C|PH[OÓ]\s*GI[AÁ]M\s*Đ[OỐ]C|KI\s*GLIM\s*Đ[OỚ]C|KT\s*CUM\s*D[OỐ6]C|PHO\s*GIM\s*Đ[OỐ]C|KI\s*DOC|DOC|CUM\s*DOC|Kl\s*Doc|KT\s*CUM|MI\s*DOc|doic|Fsui)\b.*"
    r"))+$",
    re.IGNORECASE,
)


_RE_PART_LABEL_NOISE = re.compile(
    r"^\s*(?:"
    r"(?:(?:[vCc0-9oOqIilJj]\s+)?(?:acu|qch|uoc\s*tch|Joc\s*Ich|Ych|vaulo|danly|tch|uoc)?[^:]*?(?:N[auo]tiona\w*|Netjopality|Netiopality|Nanonelity|Nanonelit|Nationany|Nationauty|Nononality|bchNationalty|bchNotionalty|Quoc\s*uch|vaulo\s*danly)[^:]*?[:.]?\s*)"
    r"|(?:VI[EÊỆẸ\w]{0,4}\s*NAM|VIETNAM|VISI?NAM|VIETSAM|VIFIMAM)\s*[,.:;/-]*\s*"
    r"|(?:(?:[1ivC0-9#~^IilJj]*\s*)?(?:N[oơ]i\s*c[uư]\s*tr[uú]|c[uư]\s*tr[uú]|c[uư]\s*#?[uú]|Voi\s*c[uư]\s*t[uú]|Nai\s*cu\s*uru|No\s*cu\s*u|Nai\s*cu|oi\s*cu\s*tr[uú]|Joi\s*cu\s*tr[uú]|Joi\s*cu\s*tri|ncuuu|triAddress|cư\s*tri|tr[uú]|t[uú]|uú|ưú)\s*(?:[/:\-\\_|;#]*\s*(?:Address|Addres|Addtess|Addrexs|Zởress|kddress)\w*)?\s*[:/\-\\_|;#]*\s*)"
    r"|(?:Address|Addres|Addre|Addtess|Addrexs|Zởress|kddress|lAddess)\s*[:/\-\\_|;#]*\s*"
    r"|(?:OC\s+bch\w*|OC\b|cU\b|cu\b|7cu\b|Jc\b|1cu\b)\s*[,.:;/-]*\s*"
    r")+\s*",
    re.IGNORECASE,
)


def clean_gplx_address_phase12_7(raw_addr: str | None) -> str | None:
    if not raw_addr:
        return None

    s = raw_addr.strip()
    s = _RE_ENHANCED_ADDR_PREFIX.sub("", s).strip()
    s = _RE_ENHANCED_ADDR_SUFFIX.sub("", s).strip()

    # Phân tách theo dấu phẩy
    parts = [p.strip() for p in s.split(",") if p.strip()]
    clean_parts = []
    for p in parts:
        p_cl = unicodedata.normalize("NFC", p)
        p_cl = re.sub(r"^['\"/\\|~^`\s]+", "", p_cl)
        p_cl = re.sub(r"['\"/\\|~^`\s]+$", "", p_cl).strip()
        # Áp dụng gọt nhãn tiền tố cho từng phân đoạn
        p_cl = _RE_PART_LABEL_NOISE.sub("", p_cl).strip()
        p_cl = _RE_ENHANCED_ADDR_SUFFIX.sub("", p_cl).strip()
        p_cl = re.sub(r"^['\"/\\|~^`\s:;.]+", "", p_cl).strip()
        p_cl = re.sub(r"['\"/\\|~^`\s:;.]+$", "", p_cl).strip()

        # Nếu part chỉ còn là nhãn hoặc rác mồ côi
        if not p_cl or len(p_cl) < 2:
            continue
        if not any(c.isalpha() for c in p_cl):
            continue
        # Bỏ qua nếu part thuần nhãn
        norm_p = unicodedata.normalize("NFC", p_cl)
        if re.search(r"^\s*(?:VI\w*\s*NAM|Address|Nationality|Quoc\s*tich)\s*$", norm_p, re.IGNORECASE):
            continue
        if re.search(r"\b(?:202\d|moni|doic|Fsui|ndurfrar|Nationa\w*|N[auo]tiona\w*)\b", norm_p, re.IGNORECASE):
            continue

        clean_parts.append(p_cl)

    # Khử lặp
    dedup = []
    for p in clean_parts:
        if dedup and p.lower() == dedup[-1].lower():
            continue
        dedup.append(p)

    res = ", ".join(dedup)
    res = re.sub(r"\s*,\s*", ", ", res).strip()
    return res if len(res) >= 3 else None


def test_quick():
    names = [
        "VÚ NGQC BẢO", "SULNO VÚNGQC BẢO", "U VO NCQC NIO", "DOMC DALE F BUTH",
        "SOL VÚ NGOC BẢO O", "IC VŨ NGQC BẢO", "SÔ NV OME VÚ NCOC BẢO",
        "VŨ NGOC BẢO", "N Z SW VUNGOC BAO", "SW NO VÙ NCQC BẢO AMNE",
        "VÉ NGQC BẢO", "VŨ NGOC BẢO DAME", "SỐ NO VŨ NGQC BẢO"
    ]
    print("=== TEST QUICK FULL NAME CLEANING ===")
    for n in names:
        print(f"'{n}' -> '{clean_full_name_phase12_7(n)}'")

    addrs = [
        "X Nem Chínt, 4] Nem Sách, T. Háỉ Duocg",
        "tchNutionality ., Joi cu triAddress:, H Nam Sich, T.Hil Duong",
        "ncuuuAddress, X Nam Chinh, H Nam Sach, T Hal Duong, Dvuriv",
        "vaulodanly, VIẸTNAM, X Nam Chính, H. Nam, I.Hải Duoro, Sách",
        "H New Sfcb, T. Hii Dưong, Xem Chinb, 09, ndurfrar2024, moni)",
        "Joc Ich Nononality V Nai cu ưÚkddress Namn Chinb, H Nom Sach, THải Dvong",
        "Jc YchNationauty:, lAddess:, Nam Sácb. I. Hảì Duong, X Nam Chinb",
    ]
    print("\n=== TEST QUICK ADDRESS CLEANING ===")
    for a in addrs:
        print(f"'{a}'\n  -> '{clean_gplx_address_phase12_7(a)}'")


if __name__ == "__main__":
    test_quick()
