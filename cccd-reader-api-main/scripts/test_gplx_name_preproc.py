"""Thử nghiệm các phương án tiền xử lý cho trường full_name GPLX:
A. Ảnh màu gốc.
B. CLAHE nhẹ trên kênh L (LAB).
C. Upscale 1.5x và 2x (Cubic & Lanczos4).
D. OCR riêng crop dòng tên định vị theo anchor.
Bảo mật: Không in PII thô của công dân ra ngoài mục đích chẩn đoán nội bộ.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.calibrated_rois import _normalize_width, RECTIFIED_BOX_GPLX_FULL_NAME, _crop_region
from services.document_orientation import get_shared_easyocr_reader
from services.field_cleaner import clean_full_name

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()
reader = get_shared_easyocr_reader()

IMG_DIR = API_DIR / "datasets" / "document_pose" / "images" / "test"
# Thử trên mẫu #01 và #06
test_files = [
    "gplx_1794202636401_499751437511627297_2033087232165695992_05b594d5fe7d894f557b72d1eda3619c_jpg.rf.97d268ccb853685a4cdaf45a9c01e4b4.jpg",
    "gplx_1794202727041_499751437511627297_2033087232165695992_25bf6fbf34808269d7ca543ee7d9a17d_jpg.rf.0e1719b62fb91fc6e5e8e3dca11c0399.jpg",
    "gplx_1794202809983_499751437511627297_2033087232165695992_73dfcbcf92f96cfb21908aa34208a543_jpg.rf.3c847596ff5e43b18aa2f89c424075b8.jpg",
]

print("Bắt đầu thử nghiệm các phương án tiền xử lý cho Họ và tên GPLX:")
print("=" * 70)


def preproc_clahe_lab(crop: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)


def preproc_upscale(crop: np.ndarray, scale: float = 2.0) -> np.ndarray:
    h, w = crop.shape[:2]
    return cv2.resize(crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LANCZOS4)


def preproc_sharpen(crop: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(crop, (0, 0), 1.5)
    return cv2.addWeighted(crop, 1.5, blurred, -0.5, 0)


for i, fn in enumerate(test_files, 1):
    img = cv2.imread(str(IMG_DIR / fn))
    if img is None:
        continue
    pose_res = pose_det.detect(img, expected_type="gplx")
    rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
    orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="gplx")
    upright = _normalize_width(orient_res.image)

    # Crop dòng tên theo box chuẩn (0.48, 0.34, 0.90, 0.42)
    name_crop = _crop_region(upright, "full_name", (0.48, 0.34, 0.90, 0.42))

    print(f"\n--- MẪU #{i} ({fn[:25]}...) ---")

    # Phương án A: Ảnh màu gốc
    res_a = reader.readtext(name_crop)
    txt_a = " ".join(t[1] for t in res_a)
    cl_a, _, _ = clean_full_name(txt_a)
    print(f"  [A. Màu gốc]      : raw='{txt_a}' -> clean='{cl_a}'")

    # Phương án B: CLAHE nhẹ
    crop_b = preproc_clahe_lab(name_crop)
    res_b = reader.readtext(crop_b)
    txt_b = " ".join(t[1] for t in res_b)
    cl_b, _, _ = clean_full_name(txt_b)
    print(f"  [B. CLAHE LAB]    : raw='{txt_b}' -> clean='{cl_b}'")

    # Phương án C1: Upscale 1.5x
    crop_c1 = preproc_upscale(name_crop, 1.5)
    res_c1 = reader.readtext(crop_c1)
    txt_c1 = " ".join(t[1] for t in res_c1)
    cl_c1, _, _ = clean_full_name(txt_c1)
    print(f"  [C1. Upscale 1.5x]: raw='{txt_c1}' -> clean='{cl_c1}'")

    # Phương án C2: Upscale 2.0x
    crop_c2 = preproc_upscale(name_crop, 2.0)
    res_c2 = reader.readtext(crop_c2)
    txt_c2 = " ".join(t[1] for t in res_c2)
    cl_c2, _, _ = clean_full_name(txt_c2)
    print(f"  [C2. Upscale 2.0x]: raw='{txt_c2}' -> clean='{cl_c2}'")

    # Phương án C3: Upscale 2.0x + Sharpen
    crop_c3 = preproc_sharpen(crop_c2)
    res_c3 = reader.readtext(crop_c3)
    txt_c3 = " ".join(t[1] for t in res_c3)
    cl_c3, _, _ = clean_full_name(txt_c3)
    print(f"  [C3. Up2x+Sharpen]: raw='{txt_c3}' -> clean='{cl_c3}'")
