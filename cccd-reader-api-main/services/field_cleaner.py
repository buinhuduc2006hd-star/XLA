"""Bộ công cụ làm sạch dữ liệu OCR nhận thức theo trường (Field-Aware Postprocessing).

Giai đoạn P1: Xử lý triệt để hiện tượng lẫn nhãn song ngữ (Việt/Anh) và ký tự rác OCR
cho thẻ Căn cước công dân (CCCD) và Giấy phép lái xe (GPLX).

Nguyên tắc thiết kế:
1. Phân biệt rõ giữa Dòng nhãn (Header label) và Dòng giá trị (Value line).
2. Xóa bỏ an toàn các biến thể OCR sai lệch (vd: LEN / NAMNE, Place oÍ origin, Placo of residence).
3. Tuyệt đối không xóa nhầm các từ hợp lệ trong tên người (Hồ, Nam, Quê, Quán...) hoặc địa chỉ.
4. Giữ nguyên chuỗi OCR thô (raw_ocr) không thay đổi để phục vụ kiểm toán và hiển thị.
5. Cung cấp hàm kiểm tra nhiễm bẩn nhãn (has_label_contamination) cho Validator.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


# ===========================================================================
# 1. BIỂU THỨC CHÍNH QUY CHO CÁC NHÃN TIÊU ĐỀ VÀ NHIỄU OCR
# ===========================================================================

# Các token nhãn rác không bao giờ là từ trong tên người Việt hợp lệ
NAME_NOISE_TOKENS: set[str] = {
    "SO", "SỐ", "SÔ", "SOL", "SÔL", "SULNO", "SUL", "SW", "SWNO", "NO", "N0",
    "IC", "JC", "MC", "BAMC", "DAUE", "DOMC", "SA", "NU", "JUIIZ", "XU", "JU", "SM",
    "DAME", "AMNE", "NAME", "FULL", "LEN", "NAMNE", "OME", "NV", "O", "0", "U", "S", "I", "J", "N", "Z",
    "DALE", "DATE", "BUTH", "BIRTH", "PTACOCNO", "LCENSE", "LICENSE",
}

# Tiêu đề trường Họ và tên
# Bao gồm: Họ và tên, Họ tên, Full name, Ho va ten, LEN / NAMNE, LEN/NAME, Fud name...
_RE_NAME_LABELS = re.compile(
    r"^\s*(?:"
    r"(?:Họ\s*(?:và|v\S*)?\s*tên|Họ\s*tên|Ho\s*va\s*ten|LEN\b|FULL\s*NAME?|NAMNE|HO\s*VA\s*TEN)"
    r"\s*(?:[/:\-\\_|]\s*(?:Full\s*name?|NAMNE?|NAME|Fud\s*name?|Họ\s*tên|Tên|TEN)?)*"
    r"|(?:S[oôó0]\s*(?:[/:\-\\_|]*\s*)?(?:No|N0|NO|SW|SỔ|SO)|S[oôó0]l\s*NO)\b"
    r"|(?:JC|MC|BAMC|DAUE|JUIO\s*L?\s*AME|JU|SA\s*NU\s*JUIIZ\s*XU|SM\s*NO|SÔL\s*NO)\b"
    r"|(?:aaine|jaine|ainc|daine|fud\s*name)\b"
    r")\s*[/:\-\\_|]*\s*",
    re.IGNORECASE,
)

# Nhận diện dòng chỉ thuần túy là nhãn họ và tên
_RE_PURE_NAME_LABEL = re.compile(
    r"^\s*(?:Họ\s*(?:và|v\S*)?\s*tên|Họ\s*tên|Ho\s*va\s*ten|Full\s*name|LEN\s*[/|\\]*\s*NAMNE?|HO\s*VA\s*TEN|NAME|NAMNE|aaine|jaine|ainc|daine)\s*[/:\-\\_|]*\s*$",
    re.IGNORECASE,
)

# Tiêu đề trường Quê quán
# Bao gồm các nhãn tiếng Việt, tiếng Anh và các biến thể OCR lỗi:
# Quê quán, Qué quan, Que quan, Que 1, Place of origin, Place oÍ origin, Place %f, Floce, onigin, ongin...
_RE_PURE_ORIGIN_LABEL = re.compile(
    r"^\s*(?:"
    # Bleed từ trên (Giới tính, Quốc tịch)
    r"(?:(?:G[li1o0][oôóơớờọỏõ0]i\s*[tuv\w]+|Sex|Gender|Male|Female|Nam\b|N[uữ]\b|Qu[oôóơớờọỏõ0]c\s*t[ií1]ch|Nationality|Vi[eêệ][tl\w]*\s*Nam)\s*[/:\-\\_|]*\s*)+"
    # Tiêu đề Quê quán tiếng Việt
    r"|(?:Qu[eêẻẽéèẹEÊ]\s*qu[aáảãạ\w]*|Cuacuan|Que\s*quan|Qué\s*quan|Qué\s*quản|Quc\s*quan|Que\s*1|Que\b|Quê\b|Qué\b|qu[aá]n\b|Ouo\b|Gun\b)"
    # Tiêu đề tiếng Anh và biến thể OCR
    r"|(?:(?:P[li1][aá]c[eo]|Floce|Piace)\s*(?:o[fíiÍìï/%\\]+|o[/|\\]+|of|0/|@f|@'|olongin)?\s*(?:origi?n?|onigi?n?|ongin|ongnn|ariqi?n?|paceorong|ongna|%f)?)"
    r"|(?:origi?n?\b|onigi?n?\b|ongin\b|Floce\b|ariqi?n?\b|paceorong\b|ongna\b|Pucyor\b)"
    r"|[\d/:\-\\_|~^.*+?!<=>@#$%&()]+"
    r")\s*[/:\-\\_|]*\s*$",
    re.IGNORECASE,
)

# Tiền tố nhãn Quê quán khi nằm cùng dòng với giá trị địa chỉ
_RE_ORIGIN_PREFIX = re.compile(
    r"^\s*(?:"
    # Bleed từ trên nếu có (chỉ match khi có từ khóa Giới tính/Sex/Quốc tịch/Nationality)
    r"(?:(?:G[li1o0][oôóơớờọỏõ0]i\s*[tuv\w]+|Sex|Gender|Qu[oôóơớờọỏõ0]c\s*t[ií1]ch|Nationality|Vi[eêệ][tl\w]*\s*Nam)\s*(?:[/:\-\\_|]*\s*(?:Nam|N[uữ]|Male|Female|Vi[eêệ][tl\w]*\s*Nam))?\s*[/:\-\\_|:]*\s*)*"
    # Tiền tố rác như '1', 'Que 1'
    r"(?:(?:Que\s*1|[0-9LIJ1]\s*[/:\-\\_|:]*)\s*)?"
    # Nhãn tiếng Việt
    r"(?:Qu[eêẻẽéèẹEÊ]\s*qu[aáảãạ\w]*|Cuacuan|Que\s*quan|Qué\s*quan|Qué\s*quản|Quc\s*quan|Que\b|Quê\b|Qué\b)?"
    r"\s*[/:\-\\_|:]*\s*"
    # Nhãn tiếng Anh
    r"(?:(?:P[li1][aá]c[eo]|Floce|Piace)\s*(?:o[fíiÍìï/%\\]+|o[/|\\]+|of|0/|@f|@'|olongin)?\s*(?:origi?n?|onigi?n?|ongin|ongnn|ariqi?n?|paceorong|ongna|%f)?|origi?n?\b|onigi?n?\b|ongin\b)?"
    r"\s*[/:\-\\_|:]*\s*"
    r")+\s*",
    re.IGNORECASE,
)

# Legacy alias để tương thích ngược
_RE_ORIGIN_LABELS = _RE_ORIGIN_PREFIX

# Tiêu đề trường Nơi thường trú
# Bao gồm: Nơi thường trú, Nơi cư trú, Place of residence, Placo of residence,
# Place o/ residence, 0fresidence, Piace of residence, ù/ Placo 0/ Ivsunce, J trú...
_RE_PURE_RESIDENCE_LABEL = re.compile(
    r"^\s*(?:"
    r"(?:N[oơ]i\s*th[uư][oờơ\w]*ng\s*tr[uú]|th[uư][oờơ\w]*ng\s*tr[uú]|N[oơ]i\s*th[uư][oờơ\w]*ng|th[uư][oờơ\w]*ng|N[oơ]i\s*c[uư]\s*tr[uú]|c[uư]\s*tr[uú]|[J1iI]\s*tr[uú]|tr[uú]\b|t[uú]\b|uú\b|ru\b|Kru\b|Noi\b|Nothuonu\b|Nonhuong\b|Nolnuonatp\b|Nơl\s*thuong\b|Noi\s*\{hrong\b)"
    r"|(?:P[li1][aá]c[eo0]\s*(?:o[fíiÍìï/%\\]+|o[/|\\]+|of|0/|@f|@'|esicenc|CfesOerc|olongin)?\s*(?:residen(?:ce|oe|c[eê]|t)|rosidence|tesidercu|Ivsunce|rcsidence|residorico|esicenc|CfesOerc)?)"
    r"|(?:residen(?:ce|oe|c[eê]|t)\b|rosidence\b|tesidercu\b|0fresidence\b|Fresidence\b|olresidence\b|residorico\b|Address\b|Ivsunce\b)"
    r"|(?:1?\s*Ploce\s*0|1?\s*Place\s*0/\s*usience|Pl[a-z0-9]+\s*[@\w/\\|%fí]+\s*resido\w*)"
    r"|[\d/:\-\\_|~^.*+?!<=>@#$%&()]+"
    r")\s*[/:\-\\_|]*\s*$",
    re.IGNORECASE,
)

# Tiền tố nhãn Nơi thường trú khi nằm cùng dòng với giá trị địa chỉ
_RE_RESIDENCE_PREFIX = re.compile(
    r"^\s*(?:"
    # Tiền tố rác như '1', 'ù/', 'J trú /'
    r"(?:[J1iIùu]\s*[/:\-\\_|]*\s*)?"
    # Nhãn tiếng Việt
    r"(?:N[oơ]i\s*th[uư][oờơ\w]*ng\s*tr[uú]|th[uư][oờơ\w]*ng\s*tr[uú]|N[oơ]i\s*th[uư][oờơ\w]*ng|th[uư][oờơ\w]*ng|N[oơ]i\s*c[uư]\s*tr[uú]|c[uư]\s*tr[uú]|[J1iI]\s*tr[uú]|tr[uú]\b|t[uú]\b|uú\b|Kru\b|Nothuonu|Nonhuong|Nơl\s*thuong)?\s*[/:\-\\_|]*\s*"
    # Nhãn tiếng Anh
    r"(?:(?:P[li1][aá]c[eo0]\s*(?:o[fíiÍìï/%\\]+|o[/|\\]+|of|0/|@'|esicenc|CfesOerc)?|0f|Fresidence)\s*(?:residen(?:ce|oe|c[eê]|t)|rosidence|tesidercu|Ivsunce|rcsidence|residorico|esicenc|CfesOerc)?|residen(?:ce|oe|c[eê]|t)\b|residorico\b|Address\b)?"
    r"\s*[/:\-\\_|:]*\s*"
    r")+\s*",
    re.IGNORECASE,
)

# Legacy alias để tương thích ngược
_RE_RESIDENCE_LABELS = _RE_RESIDENCE_PREFIX

# Các nhãn dính vào giữa chuỗi địa chỉ do nối dòng hoặc OCR gom cụm
_RE_EMBEDDED_ORIGIN_LABELS = re.compile(
    r"\b(?:Qu[eêẻẽéèẹEÊ]\s*qu[aáảãạ\w]*|Que\s*quan|Qué\s*quan)\s*[/:\-\\_|]*\s*(?:Place\s*(?:o[fíiÍìï/%\\]+|o[/|\\]+|of|0/)?\s*(?:origi?n?|ongin|ariqi?n?|%f)?|origi?n?|ongin)?\s*[/:\-\\_|:]*",
    re.IGNORECASE,
)
_RE_EMBEDDED_ENGLISH_ORIGIN = re.compile(
    r"\bPlace\s*(?:o[fíiÍìï/%\\]+|o[/|\\]+|of|0/)\s*(?:origi?n?|ongin|ariqi?n?|%f)\b\s*[/:\-\\_|:]*",
    re.IGNORECASE,
)
_RE_EMBEDDED_RESIDENCE_LABELS = re.compile(
    r"\b(?:N[oơ]i\s*th[uư][oờ]ng\s*tr[uú]|th[uư][oờ]ng\s*tr[uú]|N[oơ]i\s*c[uư]\s*tr[uú]|[J1iI]\s*tr[uú])\s*[/:\-\\_|]*\s*(?:P[li1][aá]c[eo0]\s*(?:o[fíiÍìï/%\\]+|o[/|\\]+|of|0/)?\s*(?:residen(?:ce|oe|c[eê]|t)|rosidence|tesidercu|Ivsunce|rcsidence)?)*\s*[/:\-\\_|:]*",
    re.IGNORECASE,
)
_RE_EMBEDDED_ENGLISH_RESIDENCE = re.compile(
    r"\b(?:P[li1][aá]c[eo0]\s*(?:o[fíiÍìï/%\\]+|o[/|\\]+|of|0/)?|0f)\s*(?:residen(?:ce|oe|c[eê]|t)|rosidence|tesidercu|Ivsunce|rcsidence)\b\s*[/:\-\\_|:]*",
    re.IGNORECASE,
)

# Từ 'quan' hoặc 'quán' mồ côi nằm ở cuối chuỗi quê quán (do nhãn Quê quán bị OCR ngắt sang cuối)
_RE_TRAILING_QUAN = re.compile(r"\s*[,/|\-\\_]*\s*qu[aá]n\s*$", re.IGNORECASE)

# Nhiễu số đơn lẻ từ ngày hết hạn trôi vào cuối trường thường trú (vd: ', 031' từ 27/03/2031)
_RE_TRAILING_EXPIRY_NOISE = re.compile(r"\s*[,/|\-\\_]*\s*(?:031|17031|\d{1,2}/\d{2}/\d{4}|\d{2,4})\s*$", re.IGNORECASE)

# Tiền tố nhầm từ dòng Quốc tịch phía trên lọt vào Quê quán
_RE_ORIGIN_BLEED_TOP = re.compile(
    r"^\s*(?:Quốc\s*tịch|Nationality|Việt\s*Nam)\s*[/:\-\\_|]*\s*",
    re.IGNORECASE,
)

# Nhiễu ký tự OCR đơn lẻ giữa các phân đoạn địa chỉ (vd: ', L Nam Chinh' -> ', Nam Chinh')
_RE_STRAY_MID_NOISE = re.compile(r",\s*[LIJ1]\s+", re.IGNORECASE)


# ===========================================================================
# 2. HÀM LÀM SẠCH TỪNG TRƯỜNG DỮ LIỆU
# ===========================================================================

def clean_full_name(
    raw_text: str | None,
    lines: list[Any] | None = None,
) -> tuple[str | None, str | None, bool]:
    """Làm sạch trường Họ và tên tổng quát (Universal Field Cleaning).

    Loại bỏ nhãn 'Họ và tên / Full name' và các biến thể OCR lỗi ('LEN / NAMNE', 'NAME').
    Bảo tồn trọn vẹn ký tự và dấu tiếng Việt của mọi công dân.
    Không đoán tên, không sửa theo từ điển tên cố định của một cá nhân.

    Args:
        raw_text: Chuỗi thô nhận được từ OCR.
        lines: Danh sách các dòng OCR (nếu có thông tin tọa độ / bounding box).

    Returns:
        tuple (cleaned_name, raw_name, is_clean):
        - cleaned_name: Tên chuẩn hóa in hoa hoặc None nếu rỗng.
        - raw_name: Văn bản thô ban đầu.
        - is_clean: True nếu dữ liệu hợp lệ và không còn dấu vết nhiễm bẩn nhãn.
    """
    if not raw_text:
        return None, None, True

    raw_clean = raw_text.strip()
    if not raw_clean:
        return None, None, True

    # Nếu chuỗi là dòng ngày sinh bị đọc nhầm thành họ tên
    if re.search(r"\b(?:DALE|DATE|BUTH|BIRTH)\b", raw_clean, re.IGNORECASE):
        return None, raw_clean, False

    # 1. Nếu có thông tin dòng OCR, loại bỏ các dòng thuần nhãn
    candidate_text = raw_clean
    if lines:
        kept_lines = []
        for line in lines:
            line_str = getattr(line, "text", str(line)).strip()
            if not line_str:
                continue
            if re.search(r"\b(?:DALE|DATE|BUTH|BIRTH)\b", line_str, re.IGNORECASE):
                continue
            # Nếu dòng chỉ chứa nhãn tiêu đề thì loại bỏ
            if _RE_PURE_NAME_LABEL.match(line_str):
                continue
            # Nếu dòng chứa cả nhãn ở đầu và tên ở sau, làm sạch tiền tố
            cleaned_line = _RE_NAME_LABELS.sub("", line_str).strip()
            if cleaned_line:
                kept_lines.append(cleaned_line)
        if kept_lines:
            candidate_text = " ".join(kept_lines)

    # 2. Xóa các biến thể nhãn tiền tố còn sót lại
    cleaned = _RE_NAME_LABELS.sub("", candidate_text).strip()

    # 3. Loại bỏ ký tự rác không thuộc chữ cái tiếng Việt (dấu gạch chéo, số, gạch dưới...)
    cleaned = re.sub(r"[/\\|_\-~^:;*+?!<=>@#$%&()0-9\"'\[\]{}]+", " ", cleaned)

    # 4. Lọc bỏ các token rác nhãn/mép ảnh ở đầu và đuôi
    tokens = [t.upper() for t in cleaned.split() if t.strip()]
    while tokens and (tokens[0] in NAME_NOISE_TOKENS or len(tokens[0]) == 1):
        if len(tokens) > 2 or tokens[0] in NAME_NOISE_TOKENS:
            tokens.pop(0)
        else:
            break

    while tokens and (tokens[-1] in NAME_NOISE_TOKENS or len(tokens[-1]) == 1):
        if len(tokens) > 2 or tokens[-1] in NAME_NOISE_TOKENS:
            tokens.pop(-1)
        else:
            break

    if len(tokens) < 2:
        return None, raw_clean, False

    cleaned = " ".join(tokens)
    words = cleaned.split()

    if not cleaned or len(words) < 2:
        return None, raw_clean, False

    # 5. Đánh giá tính 'clean': không còn chứa từ khóa nhãn cấm
    has_contam = has_label_contamination("full_name", cleaned)
    is_clean = not has_contam and len(words) >= 2

    return cleaned, raw_clean, is_clean


def clean_place_of_origin(
    raw_text: str | None,
    lines: list[Any] | None = None,
) -> tuple[str | None, str | None, bool]:
    """Làm sạch trường Quê quán (CCCD/GPLX).

    Loại bỏ nhãn 'Quê quán / Place of origin', 'Que 1 Place oÍ origin', các biến thể OCR lỗi,
    và các từ mồ côi ở đuôi chuỗi. Bảo vệ tuyệt đối địa danh có chứa chữ 'Quê' (vd: Xã Quê Mỹ),
    'Quán' (vd: Thị trấn Quán Hành), hoặc 'Nơi' (vd: Xã Nơi Sơn).

    Returns:
        tuple (cleaned_origin, raw_origin, is_clean)
    """
    if not raw_text:
        return None, None, True

    raw_clean = raw_text.strip()
    if not raw_clean:
        return None, None, True

    candidate_text = raw_clean
    if lines:
        kept_lines = []
        for line in lines:
            line_str = getattr(line, "text", str(line)).strip()
            if not line_str:
                continue
            # Nếu dòng chỉ chứa nhãn tiêu đề thì loại bỏ
            if _RE_PURE_ORIGIN_LABEL.match(line_str):
                continue
            # Nếu dòng là bleed của trường thường trú bên dưới -> dừng/bỏ
            if re.search(r"\b(?:residen[ce|oe]|rcsidence|N[oơ]i\s*th[uư][oờ]ng\s*tr[uú])\b", line_str, re.IGNORECASE):
                continue
            # Làm sạch tiền tố nhãn nếu nằm cùng dòng
            cleaned_line = _RE_ORIGIN_PREFIX.sub("", line_str).strip()
            # Bỏ tiếp nếu sau khi strip tiền tố dòng chỉ còn rác ngắn
            if not cleaned_line or len(cleaned_line) <= 2:
                continue
            if _RE_PURE_ORIGIN_LABEL.match(cleaned_line):
                continue
            kept_lines.append(cleaned_line)
        if kept_lines:
            candidate_text = " ".join(kept_lines)

    # 1. Xóa tiền tố nhãn quê quán
    cleaned = _RE_ORIGIN_PREFIX.sub("", candidate_text).strip()

    # 2. Xóa các cụm nhãn embedded nếu có do nối dòng
    cleaned = _RE_EMBEDDED_ORIGIN_LABELS.sub("", cleaned).strip()
    cleaned = _RE_EMBEDDED_ENGLISH_ORIGIN.sub("", cleaned).strip()

    # 3. Xóa bleed Giới tính / Quốc tịch nếu còn sót (chỉ xóa khi có nhãn Giới tính/Sex/Quốc tịch/Nationality)
    cleaned = re.sub(
        r"^\s*(?:G[li1o0][oôó0]i\s*[tuv\w]+|Sex|Gender|Qu[oôó0]c\s*t[ií1]ch|Nationality|Vi[eêệ][tl\w]*\s*Nam)\s*(?:[/:\-\\_|]*\s*(?:Nam\b|N[uữ]\b|Male|Female|Vi[eêệ][tl\w]*\s*Nam))?\s*[/:\-\\_|:]*\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    # 4. Xóa từ 'quán' mồ côi ở cuối nếu không phải tên đơn vị hành chính
    if not re.search(r"\b(quận|huyện|thị xã|xã|phường|thị trấn|phố|đường)\s+qu[aá]n$", cleaned, re.IGNORECASE):
        cleaned = _RE_TRAILING_QUAN.sub("", cleaned).strip()

    # 5. Xóa bleed Thường trú lọt vào cuối Quê quán (nếu đã có Tỉnh/Thành phố phía trước)
    m_bleed_res = re.search(
        r"(,\s*(?:Hải Dương|Hà Nội|TP\.\s*Hồ Chí Minh|Đồng Nai|Quảng Nam|Nghệ An|Bắc Giang|Hải Phòng|Đà Nẵng|Cần Thơ)[^,]*?)\s+(?:Thôn|Tổ|Số|Xóm)\s+.*$",
        cleaned,
        re.IGNORECASE,
    )
    if m_bleed_res:
        cleaned = cleaned[:m_bleed_res.end(1)].strip()

    # 6. Làm sạch dấu phân cách đầu/cuối và chuẩn hóa dấu phẩy
    cleaned = re.sub(r"^[,\-.:;/\\|\s]+", "", cleaned)
    cleaned = re.sub(r"[,\-.:;/\\|\s]+$", "", cleaned)
    cleaned = re.sub(r"\s*,\s*", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned or len(cleaned) < 3:
        return None, raw_clean, False

    has_contam = has_label_contamination("place_of_origin", cleaned)
    is_clean = not has_contam and len(cleaned) >= 5

    return cleaned, raw_clean, is_clean


def clean_residence(
    raw_text: str | None,
    lines: list[Any] | None = None,
) -> tuple[str | None, str | None, bool]:
    """Làm sạch trường Nơi thường trú (CCCD) và Nơi cư trú (GPLX).

    Loại bỏ nhãn 'Nơi thường trú / Place of residence', 'J trú / Placo of residence',
    'Place o/ residence:', 'Piace of residence:', '0fresidence', và các ký tự nhiễu giữa các dòng.
    Bảo tồn đầy đủ số nhà, địa danh và địa chỉ nhiều dòng.

    Returns:
        tuple (cleaned_residence, raw_residence, is_clean)
    """
    if not raw_text:
        return None, None, True

    raw_clean = raw_text.strip()
    if not raw_clean:
        return None, None, True

    candidate_text = raw_clean
    if lines:
        kept_lines = []
        for line in lines:
            line_str = getattr(line, "text", str(line)).strip()
            if not line_str:
                continue
            if _RE_PURE_RESIDENCE_LABEL.match(line_str):
                continue
            cleaned_line = _RE_RESIDENCE_PREFIX.sub("", line_str).strip()
            if not cleaned_line or len(cleaned_line) <= 2:
                continue
            if _RE_PURE_RESIDENCE_LABEL.match(cleaned_line):
                continue
            # Bỏ các số đơn lẻ từ bleed ngày hết hạn
            if re.match(r"^(?:031|17031|\d{1,4})$", cleaned_line):
                continue
            # Làm sạch dấu đầu đuôi từng dòng
            cleaned_line = re.sub(r"^[,\-.:;/\\|\s]+", "", cleaned_line)
            cleaned_line = re.sub(r"[,\-.:;/\\|\s]+$", "", cleaned_line)
            if cleaned_line:
                kept_lines.append(cleaned_line)
        if kept_lines:
            candidate_text = ", ".join(kept_lines)

    # 1. Xóa tiền tố nhãn nơi thường trú
    cleaned = _RE_RESIDENCE_PREFIX.sub("", candidate_text).strip()

    # 2. Xóa các nhãn embedded
    cleaned = _RE_EMBEDDED_RESIDENCE_LABELS.sub("", cleaned).strip()
    cleaned = _RE_EMBEDDED_ENGLISH_RESIDENCE.sub("", cleaned).strip()

    # 3. Xóa nhiễu ký tự đơn lẻ giữa các dòng (vd: ', L Nam Chinh')
    cleaned = _RE_STRAY_MID_NOISE.sub(", ", cleaned)

    # 4. Xóa bleed hạn dùng ở đuôi chuỗi (vd: '... Hải Dương, 031')
    cleaned = _RE_TRAILING_EXPIRY_NOISE.sub("", cleaned).strip()

    # 5. Chuẩn hóa dấu phẩy và khoảng trắng
    cleaned = re.sub(r"^[,\-.:;/\\|\s]+", "", cleaned)
    cleaned = re.sub(r"[,\-.:;/\\|\s]+$", "", cleaned)
    cleaned = re.sub(r"\s*,\s*", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned or len(cleaned) < 3:
        return None, raw_clean, False

    has_contam = has_label_contamination("residence", cleaned)
    is_clean = not has_contam and len(cleaned) >= 5

    return cleaned, raw_clean, is_clean


# Tiêu đề trường Địa chỉ / Nơi cư trú trên GPLX
_RE_GPLX_ADDR_PREFIX = re.compile(
    r"^\s*(?:"
    r"(?:(?:[vCc0-9oOqIilJj]\s+)?(?:acu|qch|uoc\s*tch|Joc\s*Ich|Ych|vaulo|danly|tch|uoc)?[^:]*?(?:N[auo]tiona\w*|Netjopality|Netiopality|Nanonelity|Nanonelit|Nationany|Nationauty|Nononality|bchNationalty|bchNotionalty|Quoc\s*uch|vaulo\s*danly)[^:]*?[:.]?\s*)"
    r"|(?:VI[EÊỆẸ\w]{0,4}\s*NAM|VIETNAM|VISI?NAM|VIETSAM|VIFIMAM)\s*[,.:;/-]*\s*"
    r"|(?:(?:[1ivC0-9#~^IilJj]*\s*)?(?:N[oơ]i\s*c[uư]\s*tr[uú]|c[uư]\s*tr[uú]|c[uư]\s*#?[uú]|Voi\s*c[uư]\s*t[uú]|Nai\s*cu\s*uru|No\s*cu\s*u|Nai\s*cu|oi\s*cu\s*tr[uú]|Joi\s*cu\s*tr[uú]|Joi\s*cu\s*tri|ncuuu|triAddress|cư\s*tri|tr[uú]|t[uú]|uú|ưú)\s*(?:[/:\-\\_|;#]*\s*(?:Address|Addres|Addtess|Addrexs|Zởress|kddress|Adaress|bruAddrexs)\w*)?\s*[:/\-\\_|;#]*\s*)"
    r"|(?:Address|Addres|Addre|Addtess|Addrexs|Zởress|kddress|lAddess|Adaress|bruAddrexs)\s*[:/\-\\_|;#]*\s*"
    r"|(?:OC\s+bch\w*|OC\b|cU\b|cu\b|7cu\b|Jc\b|1cu\b)\s*[,.:;/-]*\s*"
    r")+\s*",
    re.IGNORECASE,
)

_RE_GPLX_ADDR_SUFFIX = re.compile(
    r"(?:\s*[,/|\-\\_]*\s*(?:"
    r"(?:I?date|ngày|ngay|ndra|ndurfrar|Dvuriv|Drone)\s*.*"
    r"|(?:onth|month|thazamo|ZOthang|20thang|\d{1,2}thang|moni|nmntk|:?hane|#on\d|sontk|hanc)\b.*"
    r"|(?:n[ăâằẳẵ][mr]\s*\)?[a-z]*\s*20\d{2}|year\s*20\d{2}|nẳmhear\s*20\d{2}|nâm\s*\)\s*ear\s*20\d{2}|\)cur\s*20\d{2}|202\d|#đ\+\)aar|\)vor802\d|\)zar202\d|\d{1,2}\s*n[aăâằẳẵ][mr]|<ar)\b.*"
    r"|(?:KT\.?\s*GI[AÁ]M\s*Đ[OỐ]C|GI[AÁ]M\s*Đ[OỐ]C|PH[OÓ]\s*GI[AÁ]M\s*Đ[OỐ]C|KI\s*GLIM\s*Đ[OỚ]C|KT\s*CUM\s*D[OỐ6]C|PHO\s*GIM\s*Đ[OỐ]C|KI\s*DOC|DOC|CUM\s*DOC|Kl\s*Doc|KT\s*CUM|MI\s*DOc|doic|Fsui|ruo\s*ouMiDoc|Fo\s*ciM\s*DoC|FBOCLGI|TEO\s*GLM|KI\s*GLMM?ĐOC)\b.*"
    r"))+$",
    re.IGNORECASE,
)


def clean_gplx_address(
    raw_text: str | None,
    lines: list[Any] | None = None,
) -> tuple[str | None, str | None, bool]:
    """Làm sạch trường Nơi cư trú (Address) trên Giấy phép lái xe (GPLX).

    Loại bỏ nhãn 'Nơi cư trú / Address', 'Addres', bleed Quốc tịch phía trên,
    dòng Ngày cấp ('ngày ... tháng ... năm ...'), và chức danh ký ('KT. GIÁM ĐỐC').
    Bảo tồn trọn vẹn số nhà, tên đường, thôn, xã, huyện, tỉnh.

    Returns:
        tuple (cleaned_address, raw_address, is_clean)
    """
    if not raw_text:
        return None, None, True

    raw_clean = raw_text.strip()
    if not raw_clean:
        return None, None, True

    candidate_text = raw_clean
    if lines:
        kept_lines = []
        for line in lines:
            line_str = getattr(line, "text", str(line)).strip()
            if not line_str:
                continue
            if re.match(r"^\s*(?:N[oơ]i\s*c[uư]|Address|VIET\s*NAM|Quoc\s*tich)\b", line_str, re.IGNORECASE):
                continue
            if re.search(r"\b(?:ngày|date|tháng|month|năm|year|GIÁM\s*ĐỐC|GIAM\s*DOC|KT\s*DOC)\b", line_str, re.IGNORECASE):
                continue
            cl_line = _RE_GPLX_ADDR_PREFIX.sub("", line_str).strip()
            cl_line = _RE_GPLX_ADDR_SUFFIX.sub("", cl_line).strip()
            if cl_line:
                kept_lines.append(cl_line)
        if kept_lines:
            candidate_text = ", ".join(kept_lines)

    cleaned = _RE_GPLX_ADDR_PREFIX.sub("", candidate_text).strip()
    cleaned = _RE_GPLX_ADDR_SUFFIX.sub("", cleaned).strip()

    # Dọn dẹp ký tự rác mồ côi (vd: ", '/ ", " , /'", " / ' ", " , ' ") nằm giữa các phân đoạn
    cleaned = re.sub(r",\s*['\"/\\|~^`]+\s*", ", ", cleaned)
    cleaned = re.sub(r"\s*['\"/\\|~^`]+\s*,", ", ", cleaned)

    # Phân đoạn và làm sạch nhãn tiền tố trong từng phân đoạn
    raw_parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    parts = []
    for p in raw_parts:
        p_cl = unicodedata.normalize("NFC", p)
        p_cl = re.sub(r"^['\"/\\|~^`\s]+", "", p_cl)
        p_cl = re.sub(r"['\"/\\|~^`\s]+$", "", p_cl).strip()
        p_cl = _RE_GPLX_ADDR_PREFIX.sub("", p_cl).strip()
        p_cl = _RE_GPLX_ADDR_SUFFIX.sub("", p_cl).strip()
        p_cl = re.sub(r"^['\"/\\|~^`\s:;.]+", "", p_cl).strip()
        p_cl = re.sub(r"['\"/\\|~^`\s:;.]+$", "", p_cl).strip()

        if not p_cl or len(p_cl) < 2:
            continue
        if not any(c.isalnum() for c in p_cl):
            continue
        # Bỏ qua nếu part thuần nhãn hoặc chỉ chứa ký hiệu rác
        norm_p = unicodedata.normalize("NFC", p_cl)
        if re.search(r"^\s*(?:VI\w*\s*NAM|Address|Nationality|Quoc\s*tich)\s*$", norm_p, re.IGNORECASE):
            continue
        if re.search(r"\b(?:202\d|moni|doic|Fsui|ndurfrar|Nationa\w*|N[auo]tiona\w*|ng[aàá]y|th[aá]ng|thang|n[ăâằẳẵ][mr]|\d{1,2}\s*n[aăâằẳẵ][mr]|year|sontk|hanc|GI[AÁ]M\s*Đ?ỐC|PH[OÓ]|GLIM|CLAM|K[IÝ6]|3moo|ruo|<ar)\b", norm_p, re.IGNORECASE):
            continue

        parts.append(p_cl)

    dedup_parts: list[str] = []
    for p in parts:
        p_norm = "".join(c for c in unicodedata.normalize("NFD", p.lower()) if unicodedata.category(c) != "Mn")
        if dedup_parts:
            prev_norm = "".join(c for c in unicodedata.normalize("NFD", dedup_parts[-1].lower()) if unicodedata.category(c) != "Mn")
            if p_norm == prev_norm or p_norm in prev_norm or prev_norm in p_norm:
                if len(p) > len(dedup_parts[-1]):
                    dedup_parts[-1] = p
                continue
        dedup_parts.append(p)

    cleaned = ", ".join(dedup_parts)
    cleaned = re.sub(r"^[,\-.:;/\\|\s]+", "", cleaned)
    cleaned = re.sub(r"[,\-.:;/\\|\s]+$", "", cleaned)
    cleaned = re.sub(r"\s*,\s*", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned or len(cleaned) < 3:
        return None, raw_clean, False

    has_contam = has_label_contamination("address", cleaned)
    is_clean = not has_contam and len(cleaned) >= 5

    return cleaned, raw_clean, is_clean


# ===========================================================================
# 3. KIỂM TRA NHIỄM BẨN NHÃN (LABEL CONTAMINATION DETECTOR)
# ===========================================================================

# Tập hợp các từ khóa nhãn cấm xuất hiện trong giá trị trường đã xử lý
FORBIDDEN_NAME_KEYWORDS = [
    "HỌ VÀ TÊN", "HO VA TEN", "FULL NAME", "FULLNAME", "NAMNE",
    "LEN /", "LEN/", "/ NAMNE", "FUD NAME", "HỌ TÊN", "HO TEN",
]

FORBIDDEN_ORIGIN_KEYWORDS = [
    "PLACE OF ORIGIN", "PLACE OÍ ORIGIN", "PLACE OÏ ORIGIN", "PLACE OF",
    "QUÊ QUÁN", "QUE QUAN", "QUÉ QUAN", "PLACE OÍ", "PLACE OI", "PLACE O/",
    "PLACO OF ORIGIN", "PIACE OF ORIGIN", "FLOCE OF ORIGIN", "FLOCE",
    "GIỚI TÍNH", "GIOI TINH", "QUỐC TỊCH", "QUOC TICH",
]

FORBIDDEN_RESIDENCE_KEYWORDS = [
    "PLACE OF RESIDENCE", "PLACO OF RESIDENCE", "PLACE OF ROSIDENCE",
    "PIACE OF RESIDENCE", "PLACE O/ RESIDENCE", "PLACE OÍ RESIDENCE",
    "0FRESIDENCE", "NƠI THƯỜNG TRÚ", "NOI THUONG TRU", "J TRÚ",
    "THƯỜNG TRÚ", "THUONG TRU", "NƠI CƯ TRÚ", "NOI CU TRU", "TESIDERCU",
]


def has_label_contamination(field_name: str, text: str | None) -> bool:
    """Kiểm tra xem chuỗi giá trị có chứa nhãn song ngữ hoặc ký tự lỗi nhãn hay không.

    Dùng cho Validator để từ chối valid=true nếu dữ liệu vẫn còn dính nhãn.

    Args:
        field_name: Tên trường ('full_name', 'place_of_origin', 'residence', 'address'...)
        text: Giá trị cần kiểm tra.

    Returns:
        True nếu phát hiện có nhiễm bẩn nhãn, False nếu sạch sẽ.
    """
    if not text:
        return False

    norm_upper = unicodedata.normalize("NFD", text).upper()
    # Loại dấu để so khớp không phụ thuộc font/encoding
    norm_no_accents = "".join(ch for ch in norm_upper if unicodedata.category(ch) != "Mn")
    text_upper = text.upper()

    if field_name == "full_name":
        # 1. Kiểm tra các từ khóa nhãn cấm
        for kw in FORBIDDEN_NAME_KEYWORDS:
            if kw in text_upper or kw in norm_no_accents:
                return True
        # 2. Dấu phân cách nhãn đặc trưng
        if "/" in text or "\\" in text or "|" in text:
            return True
        # 3. Chứa chữ số
        if any(ch.isdigit() for ch in text):
            return True
        # 4. Chứa các token rác không phải tên người
        for tok in text_upper.split():
            if tok in NAME_NOISE_TOKENS:
                return True
        return False

    elif field_name in ("place_of_origin", "address"):
        for kw in FORBIDDEN_ORIGIN_KEYWORDS:
            if kw in text_upper or kw in norm_no_accents:
                return True
        if field_name == "address":
            for kw in FORBIDDEN_RESIDENCE_KEYWORDS:
                if kw in text_upper or kw in norm_no_accents:
                    return True
            for kw in [
                "NƠI CƯ TRÚ", "NOI CU TRU", "ADDRESS", "ADDRES", "ADDREXS", "KDDRESS", "ZỞRESS",
                "GIÁM ĐỐC", "GIAM DOC", "KT. GIÁM ĐỐC", "KT CUM", "KI GLIM", "DOIC", "FSUI",
                "NATIONALITY", "NATONALITY", "NONONALITY", "VAULODANLY", "JOC ICH", "TCHNUTIONALITY",
                "NCUUUADDRESS", "TRIADDRESS", "MONI", "NDURFRAR",
            ]:
                if kw in text_upper or kw in norm_no_accents:
                    return True
            if re.search(r"\b(?:ngày|date|tháng|month|năm|year)\s*\d{1,4}\b", text, re.IGNORECASE):
                return True
            if re.search(r"\b202\d\b", text):
                return True
        # Không được chứa 'Place' hoặc 'origin' nếu đứng đầu
        if re.search(r"^\s*(?:Place|Placo|Piace|Floce|Origin|Que\s*1)\b", text, re.IGNORECASE):
            return True
        # Bất kỳ dấu vết nào của tiền tố nhãn Place of / oí / o/ / %f
        if re.search(r"\bPlace\s*o[fíi/%\\]", text, re.IGNORECASE):
            return True
        # Bất kỳ biến thể nào của từ khóa nhãn tiếng Anh origin
        if re.search(r"\b(?:origi?n|ongin|ariqi?n)\b", text, re.IGNORECASE):
            return True
        if field_name == "address":
            if re.search(r"\b(?:residen[ce|oe]|rosidence|tesidercu|Ivsunce|rcsidence)\b", text, re.IGNORECASE):
                return True
        return False

    elif field_name == "residence":
        for kw in FORBIDDEN_RESIDENCE_KEYWORDS:
            if kw in text_upper or kw in norm_no_accents:
                return True
        if re.search(r"^\s*(?:Place|Placo|Piace|0fresidence|Residence|Rosidence)\b", text, re.IGNORECASE):
            return True
        if re.search(r"\bPlace\s*o[fíi/%\\]", text, re.IGNORECASE):
            return True
        if re.search(r"\b(?:residen[ce|oe]|rosidence|tesidercu|Ivsunce|rcsidence)\b", text, re.IGNORECASE):
            return True
        return False

    elif field_name == "id_number":
        # Số CCCD chỉ chứa đúng 12 chữ số
        clean_digits = re.sub(r"\D", "", text)
        return len(clean_digits) != 12

    elif field_name in ("date_of_birth", "expiry_date", "expiry"):
        # Không được chứa các từ nhãn ngày sinh hay hết hạn hoặc bleed từ quốc tịch / họ tên
        if any(w in text_upper or w in norm_no_accents for w in ["NGAY SINH", "DATE OF BIRTH", "CO GIA TRI DEN", "EXPIRY", "EXP", "VIET NAM", "VIETNAM", "QUOC TICH", "NATIONALITY"]):
            return True
        return False

    return False
