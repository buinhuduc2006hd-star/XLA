"""In chi tiết kết quả từng mẫu của test_gplx_solution_prototype để tối ưu tiếp."""
import json
import sys
from pathlib import Path

API_DIR = Path("C:/Users/bui nhu duc/XLA/cccd-reader-api-main")
GT_PATH = API_DIR / "datasets" / "ground_truth_test_45.json"

with open(GT_PATH, encoding="utf-8") as f:
    gt_data = json.load(f)

gplx_items = {k: v for k, v in gt_data.items() if "gplx" in k.lower()}

# Import prototype functions
sys.path.insert(0, str(API_DIR))
import cv2
from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.calibrated_rois import _normalize_width
from services.document_orientation import get_shared_easyocr_reader
from scripts.test_gplx_solution_prototype import extract_gplx_enhanced

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()
reader = get_shared_easyocr_reader()

print("Kiểm tra 8 mẫu đầu tiên:")
for idx, (fn, gt_item) in enumerate(list(gplx_items.items())[:8], 1):
    img_p = API_DIR / "datasets" / "document_pose" / "images" / "test" / fn
    img = cv2.imread(str(img_p))
    if img is None:
        continue
    pose_res = pose_det.detect(img, expected_type="gplx")
    if not pose_res.success:
        continue
    rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
    if not rect_res.success:
        continue
    orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="gplx")
    norm = _normalize_width(orient_res.image)
    cleaned, raw = extract_gplx_enhanced(norm, reader)

    print(f"\n#{idx:02d} ({fn[:20]}):")
    for fld in ["license_number", "full_name", "address"]:
        pred = cleaned.get(fld)
        gt = gt_item.get(fld)
        print(f"  {fld:15s} | pred: '{pred}'")
        print(f"  {'':15s} | gt  : '{gt}'")
