import sys
from pathlib import Path
import cv2

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.document_orientation import get_shared_easyocr_reader

pose_det = get_document_pose_detector()
rectifier = get_document_rectifier()
orient_corrector = get_orientation_corrector()
reader = get_shared_easyocr_reader()

img_p = Path("cccd-reader-api-main/datasets/document_pose/images/test/gplx_1794202636401_499751437511627297_2033087232165695992_05b594d5fe7d894f557b72d1eda3619c_jpg.rf.97d268ccb853685a4cdaf45a9c01e4b4.jpg")
img = cv2.imread(str(img_p))
pose_res = pose_det.detect(img, expected_type="gplx")
rect_res = rectifier.rectify_from_corners(img, pose_res.corners, card_type="gplx")
orient_res = orient_corrector.correct_orientation(rect_res.rectified_image, card_type="gplx")
orig_upright = orient_res.image
H, W = orig_upright.shape[:2]
print(f"Original upright shape: H={H}, W={W}")

# Crop từ original upright (không resize xuống 856x540)
crop_orig = orig_upright[int(0.33*H):int(0.42*H), int(0.55*W):int(0.88*W)]
res_orig = reader.readtext(crop_orig, detail=0)
print(f"OCR on original resolution crop: {res_orig}")

# Thử với CLAHE trên original
gray_orig = cv2.cvtColor(crop_orig, cv2.COLOR_BGR2GRAY)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6))
cl_orig = clahe.apply(gray_orig)
res_cl = reader.readtext(cl_orig, detail=0)
print(f"OCR on CLAHE original: {res_cl}")

# Thử với các tỷ lệ nắn phẳng khác nhau: nếu nắn phẳng GPLX theo kích thước chuẩn 1280x808 hoặc 1024x646
