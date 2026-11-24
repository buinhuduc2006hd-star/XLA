import sys
from pathlib import Path
import cv2

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.calibrated_rois import extract_calibrated_gplx_fields_with_raw
from services.adaptive_extractor import validate_full_name, validate_address, validate_license_number

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()

img_p = Path("cccd-reader-api-main/datasets/document_pose/images/test/gplx_1794202636401_499751437511627297_2033087232165695992_05b594d5fe7d894f557b72d1eda3619c_jpg.rf.97d268ccb853685a4cdaf45a9c01e4b4.jpg")
img = cv2.imread(str(img_p))
pose_res = pose_det.detect(img, expected_type="gplx")
rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="gplx")

cleaned, raw = extract_calibrated_gplx_fields_with_raw(orient_res.image)

print("KẾT QUẢ TRÍCH XUẤT MẪU #1:")
print("=" * 60)
for k in ["license_number", "full_name", "date_of_birth", "nationality", "address", "license_class", "expiry"]:
    v = cleaned.get(k)
    r = raw.get(k)
    is_val = False
    if k == "license_number":
        is_val = validate_license_number(v)
    elif k == "full_name":
        is_val = validate_full_name(v)
    elif k == "address":
        is_val = validate_address(v)
    else:
        is_val = bool(v)
    print(f"  {k:15s}: clean='{v}' | raw='{r}' | valid={is_val}")
