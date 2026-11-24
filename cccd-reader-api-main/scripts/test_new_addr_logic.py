import sys
from pathlib import Path
import cv2
import re

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.calibrated_rois import _normalize_width
from services.document_orientation import get_shared_easyocr_reader
from services.field_cleaner import clean_gplx_address, clean_full_name

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()
reader = get_shared_easyocr_reader()

img_p = Path("cccd-reader-api-main/datasets/document_pose/images/test/gplx_1794202636401_499751437511627297_2033087232165695992_05b594d5fe7d894f557b72d1eda3619c_jpg.rf.97d268ccb853685a4cdaf45a9c01e4b4.jpg")
img = cv2.imread(str(img_p))
pose_res = pose_det.detect(img, expected_type="gplx")
rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="gplx")
upright = _normalize_width(orient_res.image)
H, W = upright.shape[:2]

# Cắt khối thông tin
y1, y2 = int(0.20 * H), int(0.78 * H)
x1, x2 = int(0.28 * W), int(0.98 * W)
info_block = upright[y1:y2, x1:x2]
dets = reader.readtext(info_block)

boxes = []
for poly, txt, conf in dets:
    txt = txt.strip()
    if not txt:
        continue
    pts = [[(p[0] + x1) / W, (p[1] + y1) / H] for p in poly]
    bx_min = min(p[0] for p in pts)
    bx_max = max(p[0] for p in pts)
    by_min = min(p[1] for p in pts)
    by_max = max(p[1] for p in pts)
    boxes.append({
        "text": txt,
        "conf": float(conf),
        "xmin": bx_min,
        "xmax": bx_max,
        "ymin": by_min,
        "ymax": by_max,
        "ymid": (by_min + by_max) / 2.0,
    })

print("TẤT CẢ BOXES PHÁT HIỆN ĐƯỢC:")
for b in boxes:
    print(f"  ymid={b['ymid']:.3f}, xmin={b['xmin']:.3f}, xmax={b['xmax']:.3f} | '{b['text']}'")

# Logic lọc box địa chỉ mới:
_RE_LABEL = re.compile(r"^\s*(?:N[oơ]i\s*c[uư]|Address|Nai\s*cu|Noi\s*cu|Zởress|cư\s*trú)\b", re.IGNORECASE)
_RE_BOTTOM_CUTOFF = re.compile(r"\b(?:ng[aàá]y|date|month|th[aá]ng|n[aăâ]m|year|ear|202\d|GI[AÁ]M\s*Đ?ỐC|SỞ|GTVT)\b", re.IGNORECASE)
_RE_TOP_CUTOFF = re.compile(r"\b(?:Qu[oôó]c\s*t[ií]ch|Nationality|VI[EỆÊ]T\s*NAM)\b", re.IGNORECASE)

addr_boxes = []
for b in boxes:
    ymid = b["ymid"]
    txt = b["text"]
    # 1. Chặn dải Y: Địa chỉ thẻ PET nằm từ 0.565 đến 0.67
    if not (0.565 <= ymid <= 0.670):
        continue
    # 2. Loại bỏ nhãn Nơi cư trú
    if _RE_LABEL.search(txt):
        continue
    # 3. Loại bỏ rò rỉ dòng ngày cấp phía dưới
    if _RE_BOTTOM_CUTOFF.search(txt) and ymid > 0.65:
        continue
    # 4. Loại bỏ rò rỉ dòng Quốc tịch phía trên
    if _RE_TOP_CUTOFF.search(txt) and ymid < 0.58:
        continue
    addr_boxes.append(b)

addr_boxes.sort(key=lambda b: (round(b["ymid"], 2), b["xmin"]))
print("\nBOXES ĐƯỢC CHỌN CHO ĐỊA CHỈ:")
for b in addr_boxes:
    print(f"  ymid={b['ymid']:.3f} | '{b['text']}'")

raw_str = ", ".join(b["text"] for b in addr_boxes)
cl_str, _, is_clean = clean_gplx_address(raw_str)
print(f"\nKẾT QUẢ ĐỊA CHỈ:")
print(f"  raw   = '{raw_str}'")
print(f"  clean = '{cl_str}' (is_clean={is_clean})")
