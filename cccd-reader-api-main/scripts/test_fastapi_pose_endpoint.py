"""Kiểm thử tích hợp FastAPI API v2 với checkpoint YOLOv8-Pose thực tế qua TestClient."""

from __future__ import annotations

import io
import sys
from pathlib import Path

API_ROOT = Path(__file__).resolve().parent.parent
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200, f"Health check thất bại: {resp.status_code}"
    data = resp.json()
    assert data.get("status") == "ok", f"Status không phải ok: {data}"
    print("[PASS] GET /health: 200 OK ->", data)

def test_upload_api_v2_cccd():
    test_dir = API_ROOT / "datasets" / "document_pose" / "images" / "test"
    cccd_imgs = list(test_dir.glob("cccd_*.*"))
    assert len(cccd_imgs) > 0, "Không có ảnh CCCD test"

    img_p = cccd_imgs[0]
    with open(img_p, "rb") as f:
        file_bytes = f.read()

    files = {"file": (img_p.name, file_bytes, "image/jpeg")}
    data = {"mode": "fast", "document_type": "cccd"}

    print(f"Gửi request POST /api/v2/upload với {img_p.name}...")
    resp = client.post("/api/v2/upload", files=files, data=data)
    assert resp.status_code == 200, f"Upload API v2 thất bại ({resp.status_code}): {resp.text}"

    res = resp.json()
    assert res.get("success") is True, f"Response success không phải True: {res}"
    assert res.get("pipeline_mode") == "pose", f"Pipeline mode không phải 'pose': {res.get('pipeline_mode')}"
    assert res.get("keypoints") is not None and len(res.get("keypoints")) == 4, f"Keypoints không đủ 4 góc: {res.get('keypoints')}"
    assert res.get("processing", {}).get("rectification_success") is True, "Rectification success không phải True"

    timing = res.get("timing_ms", {})
    print(f"[PASS] POST /api/v2/upload CCCD (fast): Total={timing.get('total_ms')}ms | Pose={timing.get('detection_ms')}ms | Rect={timing.get('rectification_ms')}ms | Mode={res.get('pipeline_mode')}")

def test_upload_api_v2_gplx():
    test_dir = API_ROOT / "datasets" / "document_pose" / "images" / "test"
    gplx_imgs = list(test_dir.glob("gplx_*.*"))
    assert len(gplx_imgs) > 0, "Không có ảnh GPLX test"

    img_p = gplx_imgs[0]
    with open(img_p, "rb") as f:
        file_bytes = f.read()

    files = {"file": (img_p.name, file_bytes, "image/jpeg")}
    data = {"mode": "fast", "document_type": "gplx"}

    print(f"Gửi request POST /api/v2/upload với {img_p.name}...")
    resp = client.post("/api/v2/upload", files=files, data=data)
    assert resp.status_code == 200, f"Upload API v2 GPLX thất bại ({resp.status_code}): {resp.text}"

    res = resp.json()
    assert res.get("success") is True, f"Response success không phải True: {res}"
    assert res.get("pipeline_mode") == "pose", f"Pipeline mode không phải 'pose': {res.get('pipeline_mode')}"
    assert res.get("keypoints") is not None and len(res.get("keypoints")) == 4, f"Keypoints không đủ 4 góc: {res.get('keypoints')}"
    assert res.get("processing", {}).get("rectification_success") is True, "Rectification success không phải True"

    timing = res.get("timing_ms", {})
    print(f"[PASS] POST /api/v2/upload GPLX (fast): Total={timing.get('total_ms')}ms | Pose={timing.get('detection_ms')}ms | Rect={timing.get('rectification_ms')}ms | Mode={res.get('pipeline_mode')}")

if __name__ == "__main__":
    test_health()
    test_upload_api_v2_cccd()
    test_upload_api_v2_gplx()
    print("\n>>> TẤT CẢ FASTAPI INTEGRATION TESTS ĐỀU PASS 100% <<<")
