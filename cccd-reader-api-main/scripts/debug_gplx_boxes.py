import sys
from pathlib import Path
import cv2

API_DIR = Path(__file__).resolve().parent.parent
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.calibrated_rois import _normalize_width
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
upright = _normalize_width(orient_res.image)
H, W = upright.shape[:2]

# Cắt rộng từ y=0.30 đến 0.75, x=0.25 đến 0.95
crop = upright[int(0.28*H):int(0.75*H), int(0.25*W):int(0.95*W)]
res = reader.readtext(crop)
print(f"Image H={H}, W={W}. Crop offset: y_off={int(0.28*H)}, x_off={int(0.25*W)}")
print("=" * 60)
for bbox, text, conf in res:
    # Chuyển tọa độ bbox về tọa độ chuẩn normalized của upright (856x540)
    xs = [(p[0] + int(0.25*W))/W for p in bbox]
    ys = [(p[1] + int(0.28*H))/H for p in bbox]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    print(f"norm_box=({xmin:.3f}, {ymin:.3f}, {xmax:.3f}, {ymax:.3f}) | conf={conf:.2f} | text='{text}'")
