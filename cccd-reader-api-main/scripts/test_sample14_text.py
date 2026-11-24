import cv2, json, sys
from pathlib import Path
API_DIR = Path('C:/Users/bui nhu duc/XLA/cccd-reader-api-main')
sys.path.insert(0, str(API_DIR))
from services.document_pose_detector import get_document_pose_detector
from services.pipeline_pose import get_document_rectifier, get_orientation_corrector
from services.calibrated_rois import _normalize_width

gt_path = API_DIR / 'datasets/ground_truth_test_45.json'
with open(gt_path) as f: gt_all = json.load(f)
cccd_files = sorted([fn for fn, e in gt_all.items() if e.get('card_type') == 'cccd'])

fn = cccd_files[13] # Sample 14
img = cv2.imread(str(API_DIR / 'datasets/document_pose/images/test' / fn))
pose_res = get_document_pose_detector().detect(img, conf=0.25)
rect = get_document_rectifier().rectify_from_corners(img, pose_res.corners, card_type='cccd')
orient_res = get_orientation_corrector().correct_orientation(rect.rectified_image, card_type='cccd')
norm_img = _normalize_width(orient_res.image)
h, w = norm_img.shape[:2]

import easyocr
reader = easyocr.Reader(['vi', 'en'], gpu=False)
y1, y2 = int(0.48 * h), int(0.98 * h)
x1, x2 = int(0.24 * w), int(0.99 * w)
info_block = norm_img[y1:y2, x1:x2]
dets = reader.readtext(info_block)
print(f'Sample 14 detected {len(dets)} boxes in info block:')
for b, t, c in dets:
    print(f'   conf={c:.2f} | text="{t}"')
